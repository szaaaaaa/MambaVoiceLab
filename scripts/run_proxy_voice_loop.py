"""
Text -> Proxy-Voice TTS -> VAD + ASR + Turn Adapter -> Agent -> Assistant TTS closed-loop runner.

Lets you type text instead of speaking into a microphone:
  1. Synthesizes your text with a chosen speaker voice (proxy user audio, 24 kHz WAV).
  2. Resamples to 16 kHz and runs real Silero VAD + Whisper ASR + CausalTurnGRU.
  3. Sends the ASR transcript to the local Pi Agent (or built-in fallback reply).
  4. Synthesizes the Agent's reply with a second speaker voice (assistant audio, 24 kHz WAV).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path when invoked as `python scripts/run_proxy_voice_loop.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Force offline load from local HF cache before importing transformers/qwen_tts.
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from jiwer import cer  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from inference.asr.nemotron_streaming import NemotronStreamingASR, StreamingVAD  # noqa: E402
from inference.runtime_manager import pcm16_to_wav_bytes  # noqa: E402
from inference.tts.qwen3_tts import Qwen3StreamingTTS  # noqa: E402
from inference.turn_adapter.predictor import TurnAdapterPredictor  # noqa: E402

AVAILABLE_SPEAKERS = (
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Ryan",
    "Aiden",
    "Ono_Anna",
    "Sohee",
    "Eric",
    "Dylan",
)


def _resolve_local_hf_snapshot(model_ref: str) -> str:
    """Resolves a Hugging Face repo ID to its local cached snapshot dir when present.

    Passing a local directory avoids `transformers` calling `huggingface_hub.model_info()`
    under `fix_mistral_regex=True` in `qwen_tts`, enabling 100% offline local loading.
    """
    if Path(model_ref).exists():
        return model_ref
    hf_home = Path(os.environ.get("HF_HOME", str(REPO_ROOT / "models" / "hf_cache")))
    hub_dir = hf_home / "hub" / f"models--{model_ref.replace('/', '--')}"
    snapshots_dir = hub_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return model_ref
    ref_main = hub_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        cand = snapshots_dir / rev
        if cand.is_dir():
            return str(cand)
    snaps = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
    return str(snaps[-1]) if snaps else model_ref


def _query_agent_reply(
    user_text: str,
    history: list[dict[str, str]],
    *,
    disable_pi_cli: bool = False,
) -> str:
    """Calls the local `pi` CLI when available, otherwise returns a short local Chinese reply."""
    launcher = os.path.join(os.path.expanduser("~"), ".pi", "agent", "bin", "pi-launcher.js")
    node_exe = shutil.which("node")
    pi_exe = shutil.which("pi")
    has_launcher = False
    if node_exe:
        try:
            has_launcher = os.path.exists(launcher)
        except OSError:
            has_launcher = False
    if (
        disable_pi_cli
        or os.getenv("VOICE_AGENT_DISABLE_PI_CLI") == "1"
        or (not has_launcher and not pi_exe)
    ):
        return f"收到，你刚才说的是：{user_text}"

    context_lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-8:]]
    prompt = "\n".join(context_lines) if context_lines else user_text
    model_override = os.getenv("VOICE_AGENT_PI_MODEL")
    cmd = [node_exe, launcher] if (node_exe and has_launcher) else [pi_exe or "pi"]
    pi_args = [
        "-p",
        "--no-session",
        "--no-mcp",
        "--no-extensions",
        "--no-approve",
        "--thinking",
        "off",
        "--tools",
        "read,grep,find,ls",
        *(["--model", model_override] if model_override else []),
        "--append-system-prompt",
        "你是 VoiceAgent，一个简洁自然的中文语音助手。请始终用口语化、简短的中文回复，不要输出代码块或 Markdown 符号。",
        prompt,
    ]
    try:
        proc = subprocess.run(
            [*cmd, *pi_args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"Pi Agent 响应超时，本地已收到：{user_text}"

    reply = proc.stdout.decode("utf-8", errors="replace").strip()
    if not reply:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        return f"Pi Agent 未返回内容（{err[:80]}）" if err else "暂时没有收到回复。"
    return reply


def _resample_24k_to_16k(pcm_24k: np.ndarray, src_sr: int) -> np.ndarray:
    wav_f32 = pcm_24k.astype(np.float32) / 32768.0
    if src_sr == 16000:
        wav_16k = wav_f32
    elif src_sr == 24000:
        wav_16k = resample_poly(wav_f32, 2, 3).astype(np.float32)
    else:
        gcd = int(np.gcd(src_sr, 16000))
        wav_16k = resample_poly(wav_f32, 16000 // gcd, src_sr // gcd).astype(np.float32)
    return np.clip(wav_16k * 32767.0, -32768, 32767).astype("<i2")


def _play_pcm(pcm16: np.ndarray, sample_rate: int) -> None:
    try:
        import sounddevice as sd

        audio_f32 = pcm16.astype(np.float32) / 32768.0
        sd.play(audio_f32, samplerate=sample_rate)
        sd.wait()
    except Exception as exc:
        print(f"  [播放跳过] 无法调用扬声器：{exc}", flush=True)


def _save_wav(path: Path, pcm16: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm16_to_wav_bytes(pcm16, sample_rate))


class ProxyVoiceLoop:
    def __init__(
        self,
        *,
        user_speaker: str = "Uncle_Fu",
        assistant_speaker: str = "Vivian",
        language: str = "Chinese",
        asr_language: str = "zh",
        asr_model: str = "openai/whisper-base",
        tts_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        out_dir: Path = REPO_ROOT / "outputs" / "proxy_loop",
        play_audio: bool = False,
        disable_pi_cli: bool = False,
    ) -> None:
        self.user_speaker = user_speaker
        self.assistant_speaker = assistant_speaker
        self.out_dir = out_dir
        self.play_audio = play_audio
        self.disable_pi_cli = disable_pi_cli
        self.history: list[dict[str, str]] = []
        self.turn_index = 0

        resolved_tts = _resolve_local_hf_snapshot(tts_model)
        resolved_asr = _resolve_local_hf_snapshot(asr_model)
        os.environ["VOICE_AGENT_TTS_LANGUAGE"] = language
        os.environ["VOICE_AGENT_ASR_LANGUAGE"] = asr_language
        os.environ["VOICE_AGENT_HF_ASR_MODEL"] = resolved_asr
        if disable_pi_cli:
            os.environ["VOICE_AGENT_DISABLE_PI_CLI"] = "1"

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        print(f"[初始化] 设备: {self.device}，正在加载本地四模型（离线缓存）...", flush=True)
        t0 = time.perf_counter()
        self.vad = StreamingVAD(sample_rate=16000, use_silero=True)
        self.tts = Qwen3StreamingTTS(
            model_id=resolved_tts,
            device=self.device,
            load_heavy_model=True,
        )
        if self.tts._model is None:
            raise RuntimeError(
                f"未能加载 Qwen3-TTS 模型 ({tts_model})，请检查 {os.environ['HF_HOME']} 缓存。"
            )
        self.asr = NemotronStreamingASR(device=self.device, load_heavy_model=True)
        if self.asr._hf_asr_model is None and self.asr._nemo_model is None:
            raise RuntimeError(
                f"未能加载 Whisper ASR 模型 ({asr_model})，请检查 {os.environ['HF_HOME']} 缓存。"
            )
        self.turn_adapter = TurnAdapterPredictor(
            checkpoint_path=str(REPO_ROOT / "models" / "turn_adapter" / "causal_gru_best.pt"),
            device=self.device,
        )
        load_s = time.perf_counter() - t0
        print(
            f"[初始化完成] 耗时 {load_s:.2f}s | VAD={self.vad.backend_name} | "
            f"ASR={asr_model} | TTS={tts_model} | "
            f"替身音色={self.user_speaker} -> 助手音色={self.assistant_speaker}",
            flush=True,
        )

    def _synthesize_with_speaker(self, text: str, speaker: str) -> np.ndarray:
        language = os.environ.get("VOICE_AGENT_TTS_LANGUAGE", "Chinese")
        # 12.5 Hz codec -> ~12.5 tokens/sec; cap max_new_tokens to prevent runaway decoding.
        max_new_tokens = max(96, min(400, len(text) * 8 + 48))
        with torch.no_grad():
            wavs, sr = self.tts._model.generate_custom_voice(
                text=text,
                language=language,
                speaker=speaker,
                max_new_tokens=max_new_tokens,
            )
        if isinstance(sr, int) and sr > 0:
            self.tts.sample_rate = sr
        arr = np.asarray(wavs[0], dtype=np.float32)
        return np.clip(arr * 32767.0, -32768, 32767).astype("<i2")

    def run_turn(self, input_text: str) -> dict[str, Any]:
        self.turn_index += 1
        turn_id = f"turn_{self.turn_index:02d}"
        session_id = "proxy_loop"
        print(f"\n================ {turn_id} ================", flush=True)
        print(f"[1/4 输入文字] {input_text}", flush=True)

        # 1. Proxy User TTS
        t0 = time.perf_counter()
        user_pcm_24k = self._synthesize_with_speaker(input_text, self.user_speaker)
        if self.device == "cuda":
            torch.cuda.synchronize()
        user_tts_s = time.perf_counter() - t0
        user_dur_s = user_pcm_24k.size / float(self.tts.sample_rate)
        user_wav_path = self.out_dir / f"{turn_id}_user_{self.user_speaker}.wav"
        _save_wav(user_wav_path, user_pcm_24k, self.tts.sample_rate)
        print(
            f"[1/4 替身人声({self.user_speaker})] 时长 {user_dur_s:.2f}s | "
            f"合成耗时 {user_tts_s:.2f}s (RTF={user_tts_s / max(user_dur_s, 1e-3):.2f}) | "
            f"已保存: {user_wav_path}",
            flush=True,
        )
        if self.play_audio:
            _play_pcm(user_pcm_24k, self.tts.sample_rate)

        # 2. Resample -> Silero VAD -> Whisper ASR -> CausalTurnGRU
        pcm_16k = _resample_24k_to_16k(user_pcm_24k, self.tts.sample_rate)
        self.vad.reset()
        vad_probs = [
            self.vad.score_frame(pcm_16k[i : i + 512])
            for i in range(0, max(1, pcm_16k.size - 512), 512)
        ]
        max_vad = max(vad_probs) if vad_probs else 0.0

        self.asr.reset_state(session_id)
        self.turn_adapter.reset_state(session_id)
        t_asr = time.perf_counter()
        step_out = self.asr.process_chunk(
            session_id, pcm_16k, is_speech=True, extract_features=True
        )
        final_out = self.asr.finalize_utterance(session_id)
        if self.device == "cuda":
            torch.cuda.synchronize()
        asr_s = time.perf_counter() - t_asr
        recognized_text = final_out.partial_text.strip()
        roundtrip_cer = (
            float(cer(input_text.strip().lower(), recognized_text.lower()))
            if recognized_text
            else 1.0
        )

        turn_pred = None
        if step_out.encoder_taps is not None:
            turn_pred = self.turn_adapter.step(
                session_id, step_out.encoder_taps, assistant_speaking=False
            )

        print(
            f"[2/4 VAD+ASR+轮次] VAD峰值={max_vad:.3f} | ASR耗时={asr_s * 1000:.1f}ms | "
            f"回环CER={roundtrip_cer:.4f}",
            flush=True,
        )
        print(f"     ASR识别结果: {recognized_text}", flush=True)
        if turn_pred is not None:
            print(
                f"     TurnGRU预测: completion={turn_pred.p_completion:.3f}, "
                f"floor_taking={turn_pred.p_floor_taking:.3f}, "
                f"backchannel={turn_pred.p_non_floor_feedback:.3f} "
                f"({turn_pred.inference_time_ms:.2f}ms)",
                flush=True,
            )

        # 3. Agent Turn (takes ASR output, NOT raw typed text, to test true voice roundtrip!)
        agent_input = recognized_text or input_text
        self.history.append({"role": "user", "content": agent_input})
        t_agent = time.perf_counter()
        reply_text = _query_agent_reply(
            agent_input,
            list(self.history),
            disable_pi_cli=self.disable_pi_cli,
        )
        agent_s = time.perf_counter() - t_agent
        self.history.append({"role": "assistant", "content": reply_text})
        print(f"[3/4 Agent回复] 耗时 {agent_s:.2f}s | 内容: {reply_text}", flush=True)

        # 4. Assistant TTS
        t_asst = time.perf_counter()
        asst_pcm_24k = self._synthesize_with_speaker(reply_text, self.assistant_speaker)
        if self.device == "cuda":
            torch.cuda.synchronize()
        asst_tts_s = time.perf_counter() - t_asst
        asst_dur_s = asst_pcm_24k.size / float(self.tts.sample_rate)
        asst_wav_path = self.out_dir / f"{turn_id}_assistant_{self.assistant_speaker}.wav"
        _save_wav(asst_wav_path, asst_pcm_24k, self.tts.sample_rate)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if self.device == "cuda"
            else 0.0
        )
        print(
            f"[4/4 助手人声({self.assistant_speaker})] 时长 {asst_dur_s:.2f}s | "
            f"合成耗时 {asst_tts_s:.2f}s (RTF={asst_tts_s / max(asst_dur_s, 1e-3):.2f}) | "
            f"峰值显存 {peak_vram_mb} MB | 已保存: {asst_wav_path}",
            flush=True,
        )
        if self.play_audio:
            _play_pcm(asst_pcm_24k, self.tts.sample_rate)

        return {
            "turn_id": turn_id,
            "input_text": input_text,
            "recognized_text": recognized_text,
            "roundtrip_cer": round(roundtrip_cer, 4),
            "reply_text": reply_text,
            "user_wav": str(user_wav_path),
            "assistant_wav": str(asst_wav_path),
            "peak_vram_mb": peak_vram_mb,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="用合成人声代替真人说话，跑通 TTS -> ASR -> TurnGRU -> Agent -> TTS 全闭环。"
    )
    parser.add_argument("--text", type=str, default=None, help="单轮测试文本；不传则进入交互输入模式")
    parser.add_argument(
        "--user-speaker",
        type=str,
        default="Uncle_Fu",
        choices=AVAILABLE_SPEAKERS,
        help="替身发音音色（默认 Uncle_Fu）",
    )
    parser.add_argument(
        "--assistant-speaker",
        type=str,
        default="Vivian",
        choices=AVAILABLE_SPEAKERS,
        help="助手回复音色（默认 Vivian）",
    )
    parser.add_argument("--language", type=str, default="Chinese", help="TTS 语言（默认 Chinese）")
    parser.add_argument("--asr-language", type=str, default="zh", help="ASR 语言（默认 zh）")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "outputs" / "proxy_loop"),
        help="输出 WAV 目录",
    )
    parser.add_argument("--play", action="store_true", help="合成后直接通过扬声器播放")
    parser.add_argument("--mock-agent", action="store_true", help="跳过本机 Pi CLI，使用内置快速回复")
    args = parser.parse_args()

    loop = ProxyVoiceLoop(
        user_speaker=args.user_speaker,
        assistant_speaker=args.assistant_speaker,
        language=args.language,
        asr_language=args.asr_language,
        out_dir=Path(args.out_dir),
        play_audio=args.play,
        disable_pi_cli=args.mock_agent,
    )

    if args.text:
        loop.run_turn(args.text)
        return

    print(
        "\n进入交互模式：输入文字回车即可触发【替身发音 -> ASR识别 -> Agent回复 -> 助手发音】。"
        "输入 exit 或 quit 退出。",
        flush=True,
    )
    while True:
        try:
            line = input("\n你输入> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。", flush=True)
            break
        if not line:
            continue
        if line.lower() in ("exit", "quit", "q"):
            break
        loop.run_turn(line)


if __name__ == "__main__":
    main()
