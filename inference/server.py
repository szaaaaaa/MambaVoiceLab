"""
Local FastAPI + WebSocket speech inference & experiment control server (V2.0).
Binds strictly to 127.0.0.1 by default; supports:
- Controller + Observer multi-client WebSocket broadcast (Pi /voice + Desktop Workbench)
- Dual audio transport modes: `local_device` (WASAPI daemon) & `ws_pcm` (binary PCM stream)
- Streaming VAD / ASR / CausalTurnGRU / Qwen3-TTS inference with instant barge-in cancel
- REST v1 endpoints for device discovery, Checkpoint Registry hot-swap, A/B eval & experiments
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import shutil
from collections import deque
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import inference.model_hub  # noqa: F401  # Lock all model caches under <repo>/models first.
from inference.audio_io import (
    HardwarePlaybackCursor,
    LocalAudioDaemon,
    compute_rms_db,
    list_audio_devices,
    trace_ms,
)
from inference.dictation import DictationController
from inference.interruption_recording import mount_recordings
from inference.protocol import (
    EventEnvelope,
    StreamKind,
    decode_audio_frame,
    encode_audio_frame,
    make_event,
)
from inference.runtime_manager import VALID_TURN_STRATEGIES, InferenceRuntimeManager, wav_bytes_to_pcm16_16k
from inference.tts.base import TTSChunk
from inference.turn_adapter.listener import CUE_TAG, Listener
from inference.turn_adapter.shared_tail import SharedTail
from inference.turn_adapter.smart_turn import SMART_TURN_SAMPLES

# Keep the hesitation vocabulary in sync with packages/interaction/turn-manager.ts.
_ZH_HOLD = ("那个", "然后", "就是", "但是", "因为", "所以", "如果", "或者", "嗯", "呃",
            "比如说", "例如", "改成", "改为", "请帮我", "麻烦帮我",
            "也就是说", "我的意思是", "我说的是", "这个是", "那个是", "然后再", "再从")
_ZH_REQUEST_PREFIX = frozenset(("请问", "我想问一下", "我想知道", "能不能帮我",
                                "那么", "我想", "我觉得", "我认为", "在从", "从", "帮我"))
_ZH_TIME_CLAUSE = re.compile(r"(?:^|[，,。！？!?]|我的意思是)\s*当[^，,。！？!?]+(?:之后|以后|的时候)$")
_EN_HOLD = frozenset("um uh er and or but so because like well the a to of that".split())


def _looks_incomplete(text: str) -> bool:
    text = text.strip().lower()
    if text.endswith(("...", "…", ",", "，", "、", "-", "—")):
        return True
    text = re.sub(r"[.,!?;:。！？，、；：]+$", "", text).rstrip()
    return (text in _ZH_REQUEST_PREFIX or text.endswith(_ZH_HOLD) or bool(_ZH_TIME_CLAUSE.search(text))
            or (bool(text) and text.split()[-1] in _EN_HOLD))


class AgentTurnRequest(BaseModel):
    session_id: str
    turn_id: str
    user_text: str
    history: list[dict[str, Any]] = []
    agent_mode: str = "conversation"
    permission_level: str = "ask"


class ApprovalDecisionRequest(BaseModel):
    approval_id: str
    approved: bool
    source: str = "ui"
    reason: str = ""


class ActivateModelRequest(BaseModel):
    task: str
    checkpoint_id: str
    checkpoint_path: str | None = None


class VoiceSettingsRequest(BaseModel):
    audio_frontend: str | None = None
    noise_suppression: bool | None = None
    auto_gain_control: bool | None = None
    vad_start: float | None = None
    vad_end: float | None = None
    turn_strategy: str | None = None
    barge_in: str | None = None


class AbTestAsrRequest(BaseModel):
    audio_base64: str
    checkpoint_ids: list[str] = Field(default_factory=list)
    reference_text: str | None = None


class AbTestTtsRequest(BaseModel):
    text: str
    checkpoint_ids: list[str] = Field(default_factory=list)
    blind: bool = True
    speaker_profile: str = "default"


class DictationStartRequest(BaseModel):
    input_device: int | str | None = None


class DictationTranscribeRequest(BaseModel):
    audio_base64: str


_HIGH_RISK_KEYWORDS = (
    "delete ",
    "remove ",
    "rm ",
    "format ",
    "shutdown",
    "删除",
    "清空",
    "执行命令",
    "写文件",
    "修改文件",
)


def _needs_explicit_approval(req: AgentTurnRequest) -> dict[str, Any] | None:
    lowered = req.user_text.lower()
    if any(k in lowered for k in _HIGH_RISK_KEYWORDS):
        if req.agent_mode == "conversation" or req.permission_level != "trusted":
            return {
                "approvalId": f"appr_{req.turn_id}",
                "toolName": "workspace.action",
                "impactSummary": f"Requested potentially side-effecting action: {req.user_text[:120]}",
                "targetPath": None,
                "command": req.user_text[:120],
            }
    return None


async def _run_pi_turn(req: AgentTurnRequest) -> dict[str, Any]:
    """Bridges standalone sandbox turns to the locally installed `pi` CLI."""
    pending = _needs_explicit_approval(req)
    if pending is not None:
        return {
            "reply": "该操作可能会修改本地文件或系统状态，请在弹窗中点击确认，或者直接说“确认”。",
            "tool_calls": [],
            "pending_approval": pending,
        }

    launcher = os.path.join(os.path.expanduser("~"), ".pi", "agent", "bin", "pi-launcher.js")
    node_exe = shutil.which("node")
    pi_exe = shutil.which("pi")
    if os.getenv("VOICE_AGENT_DISABLE_PI_CLI") == "1" or (
        not (node_exe and os.path.exists(launcher)) and not pi_exe
    ):
        return {
            "reply": f"已收到你的消息：{req.user_text}",
            "tool_calls": [],
            "pending_approval": None,
        }

    tools_flag = "read,grep,find,ls"
    if req.agent_mode == "action" and req.permission_level == "trusted":
        tools_flag = "read,grep,find,ls,write,edit"

    context_lines = [
        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in req.history[-8:]
    ]
    prompt = "\n".join(context_lines) if context_lines else req.user_text
    model_override = os.getenv("VOICE_AGENT_PI_MODEL")
    cmd = (
        [node_exe, launcher]
        if (node_exe and os.path.exists(launcher))
        else [pi_exe or "pi"]
    )
    pi_args = [
        "-p",
        "--no-session",
        "--no-mcp",
        "--no-extensions",
        "--no-approve",
        "--thinking",
        "off",
        "--tools",
        tools_flag,
        *(["--model", model_override] if model_override else []),
        "--append-system-prompt",
        (
            "你是 VoiceAgent，一个简洁自然的中文语音助手。"
            "请始终使用清晰、口语化的中文简短回复，避免输出大段代码或 Markdown 符号，适合直接语音朗读。"
        ),
        prompt,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        *pi_args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=12.0)
    except TimeoutError:
        proc.kill()
        return {
            "reply": f"Pi Agent 响应超时，本地语音已收到：{req.user_text}",
            "tool_calls": [],
            "pending_approval": None,
        }

    reply = stdout_b.decode("utf-8", errors="replace").strip()
    if not reply:
        err = stderr_b.decode("utf-8", errors="replace").strip()
        reply = f"Pi Agent 未返回内容（{err[:120]}）。" if err else "暂时没有收到回复。"
    return {"reply": reply, "tool_calls": [], "pending_approval": None}


def _cursor_event(session_id: str, cursor: HardwarePlaybackCursor) -> EventEnvelope:
    return make_event(
        "playback.cursor",
        session_id,
        {
            "mode": cursor.mode,
            "played_char_index": cursor.played_char_index,
            "played_duration_ms": cursor.played_duration_ms,
            "generation_id": cursor.generation_id or None,
            "turn_id": cursor.turn_id or None,
        },
        turn_id=cursor.turn_id or None,
        generation_id=cursor.generation_id or None,
    )


def create_app(
    manager: InferenceRuntimeManager | None = None,
    *,
    audio_daemon: LocalAudioDaemon | None = None,
) -> FastAPI:
    runtime = manager or InferenceRuntimeManager()
    headless_audio = os.getenv("VOICE_AGENT_HEADLESS_AUDIO") == "1"
    daemon = audio_daemon or LocalAudioDaemon(
        input_sample_rate=16000,
        output_sample_rate=runtime.tts.sample_rate,
        aec_enabled=bool(runtime.config.get("audio", {}).get("aec_enabled", True)),
        headless=headless_audio,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        runtime.start_background_preload()
        try:
            yield
        finally:
            try:
                if daemon.interruption_recording:
                    await asyncio.to_thread(daemon.interruption_recording.stop, "backend_shutdown")
            finally:
                runtime.stop_background_preload()
                if runtime.asr.asr_engine == "qwen3_gguf":
                    await asyncio.to_thread(runtime.asr.unload_models)
                if runtime.melo_tts is not None:
                    runtime.melo_tts.close()
                daemon.close()

    app = FastAPI(
        title="VoiceAgent Local Speech Core & Workbench Server",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "null"],
        allow_origin_regex=r"^(file://.*|http://127\.0\.0\.1:\d+|http://localhost:\d+)$",
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runtime = runtime
    app.state.audio_daemon = daemon
    dictation = DictationController(runtime, daemon)
    app.state.dictation = dictation

    pending_approvals: dict[str, AgentTurnRequest] = {}
    observers: dict[int, tuple[WebSocket, asyncio.Lock]] = {}
    latency_listeners: set[asyncio.Queue[dict[str, Any]]] = set()
    model_op_lock = asyncio.Lock()
    local_controller: tuple[int, str] | None = None
    local_controller_trace_version = 0

    def trace_latency(trace_id: str, stage: str, at_ms: float, **metadata: Any) -> None:
        mark = {"traceId": trace_id, "stage": stage, "atMs": at_ms, **metadata}
        if recording := daemon.interruption_recording:
            recording.push("event", dict(type="latency.mark", mark=mark), recording.origin + (at_ms - recording.wall_ms) / 1000)
        for queue in latency_listeners:
            if queue.full():
                queue.get_nowait()
                queue.get_nowait()
                queue.put_nowait({"kind": "dropped"})
            queue.put_nowait(mark)

    def record_event(kind: str, component: str, **data: Any) -> None:
        if recording := daemon.interruption_recording:
            recording.push("event", dict(type=kind, component=component, **data))

    @app.websocket("/ws/v1/latency")
    async def latency_ws(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if origin and not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost)(?::\d+)?", origin):
            await ws.close(code=1008)
            return
        await ws.accept()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=512)
        latency_listeners.add(queue)

        async def send_marks() -> None:
            await ws.send_json({"kind": "ready"})
            while True:
                await ws.send_json(await queue.get())

        sender = asyncio.create_task(send_marks())
        try:
            async for _ in ws.iter_text():
                pass
        finally:
            latency_listeners.discard(queue)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    async def broadcast_to_observers(event: EventEnvelope) -> None:
        if not observers:
            return
        payload_text = event.model_dump_json()
        stale_ids: list[int] = []
        for obs_id, (obs_ws, obs_lock) in list(observers.items()):
            try:
                async with obs_lock:
                    await obs_ws.send_text(payload_text)
            except Exception:
                stale_ids.append(obs_id)
        for obs_id in stale_ids:
            observers.pop(obs_id, None)

    def _gpu_snapshot_event(session_id: str) -> EventEnvelope:
        vram = runtime.vram_telemetry()
        return make_event(
            "telemetry.gpu",
            session_id,
            {
                "device": vram["device"],
                "allocated_mb": vram["allocated_mb"],
                "reserved_mb": vram["reserved_mb"],
                "total_mb": vram["total_mb"],
                "active_models": runtime.models_info(),
            },
        )

    def shared_tail_enabled() -> bool:
        return (
            os.getenv("VOICE_AGENT_SHARED_TAIL") == "1" and runtime.turn_strategy == "hybrid"
            and runtime.asr.asr_engine == "qwen3_gguf"
        )

    def voice_settings() -> dict[str, Any]:
        return {
            **({"shared_tail": True} if shared_tail_enabled() else {}),
            "audio_frontend": daemon.audio_frontend_info(),
            "noise_suppression": daemon.noise_suppression,
            "auto_gain_control": daemon.auto_gain_control,
            "vad_start": runtime.vad_start_threshold,
            "vad_end": runtime.vad_end_threshold,
            "turn_strategy": runtime.turn_strategy,
            "turn_config": runtime.config.get("turn_manager", {}),
            "barge_in": runtime.barge_in,
        }

    mount_recordings(
        app, Path(__file__).resolve().parent.parent / "data" / "recordings" / "interruptions", daemon,
        lambda: dict(settings=voice_settings(), models=runtime.models_info(), devices=list_audio_devices(),
                     active_devices=daemon.recording_devices(),
                     reference="pre-AEC PortAudio microphone input and device callback playback"),
    )

    @app.patch("/v1/voice/settings")
    async def update_voice_settings(req: VoiceSettingsRequest) -> dict[str, Any]:
        start = req.vad_start if req.vad_start is not None else runtime.vad_start_threshold
        end = req.vad_end if req.vad_end is not None else runtime.vad_end_threshold
        if not 0 < end <= start < 1:
            raise HTTPException(status_code=400, detail="VAD 阈值须满足 0 < 结束阈值 ≤ 起音阈值 < 1")
        if req.turn_strategy is not None and req.turn_strategy not in VALID_TURN_STRATEGIES:
            raise HTTPException(status_code=400, detail="无效的轮次控制策略")
        if req.barge_in is not None and req.barge_in not in ("final", "partial"):
            raise HTTPException(status_code=400, detail="无效的打断策略")
        try:
            if req.turn_strategy == "smart_turn":
                runtime.ensure_smart_turn()
            if any(value is not None for value in (req.audio_frontend, req.noise_suppression, req.auto_gain_control)):
                daemon.set_audio_frontend(req.audio_frontend, noise_suppression=req.noise_suppression,
                                          auto_gain_control=req.auto_gain_control)
        except (ValueError, ImportError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        runtime.vad_start_threshold, runtime.vad_end_threshold = start, end
        if req.turn_strategy is not None:
            runtime.set_turn_strategy(req.turn_strategy)
        if req.barge_in is not None:
            runtime.barge_in = req.barge_in
        return voice_settings()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "2.0.0",
            "latency_trace_version": 2,
            "turn_diagnostics_version": 1,
            "interruption_trace_version": 1,
            "latency_trace_controller": local_controller_trace_version if local_controller else None,
            "vram": runtime.vram_telemetry(),
            "models": runtime.models_info(),
            "preload": runtime.preload_status(),
            "observers_connected": len(observers),
            "audio_capture_active": daemon.is_capturing,
            "audio_output": daemon.output_health,
            "dictation_active": dictation.active,
            "voice_settings": voice_settings(),
        }

    @app.post("/v1/dictation/start")
    async def v1_dictation_start(req: DictationStartRequest | None = None) -> dict[str, Any]:
        nonlocal local_controller
        local_controller = None
        daemon.cancel()
        daemon.headphones = False
        try:
            return dictation.start(input_device=req.input_device if req else None)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/dictation/stop")
    async def v1_dictation_stop() -> dict[str, Any]:
        try:
            pcm = dictation.stop()
            return await asyncio.to_thread(dictation.transcribe_pcm16, pcm)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/dictation/cancel")
    async def v1_dictation_cancel() -> dict[str, Any]:
        return dictation.cancel()

    @app.post("/v1/dictation/transcribe")
    async def v1_dictation_transcribe(req: DictationTranscribeRequest) -> dict[str, Any]:
        try:
            raw_b64 = req.audio_base64.split(",", 1)[-1].strip()
            raw = base64.b64decode(raw_b64)
            return await asyncio.to_thread(dictation.transcribe_raw, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/models")
    async def models() -> dict[str, Any]:
        return runtime.models_info()

    @app.get("/v1/devices")
    async def v1_devices() -> dict[str, Any]:
        return list_audio_devices()

    @app.get("/v1/models/registry")
    async def v1_models_registry() -> dict[str, Any]:
        return runtime.list_registry()

    @app.post("/v1/models/activate")
    async def v1_models_activate(req: ActivateModelRequest) -> dict[str, Any]:
        async with model_op_lock:
            try:
                updated = await asyncio.to_thread(
                    runtime.activate_checkpoint,
                    req.task,
                    req.checkpoint_id,
                    checkpoint_path=req.checkpoint_path,
                )
            except (ValueError, FileNotFoundError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        await broadcast_to_observers(_gpu_snapshot_event("system"))
        return updated

    @app.post("/v1/ab-test/asr")
    async def v1_ab_test_asr(req: AbTestAsrRequest) -> dict[str, Any]:
        async with model_op_lock:
            try:
                raw_b64 = req.audio_base64.split(",", 1)[-1].strip()
                raw = base64.b64decode(raw_b64)
                pcm_16k = wav_bytes_to_pcm16_16k(raw)
                return await asyncio.to_thread(
                    runtime.run_ab_asr,
                    pcm_16k,
                    req.checkpoint_ids,
                    reference_text=req.reference_text,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/ab-test/tts")
    async def v1_ab_test_tts(req: AbTestTtsRequest) -> dict[str, Any]:
        async with model_op_lock:
            try:
                return await runtime.run_ab_tts(
                    req.text,
                    req.checkpoint_ids,
                    blind=req.blind,
                    speaker_profile=req.speaker_profile,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/experiments")
    async def v1_experiments() -> dict[str, Any]:
        return runtime.list_experiments()

    @app.post("/api/agent/turn")
    async def api_agent_turn(req: AgentTurnRequest) -> dict[str, Any]:
        res = await _run_pi_turn(req)
        if res.get("pending_approval"):
            appr_id = str(res["pending_approval"]["approvalId"])
            pending_approvals[appr_id] = req
        return res

    @app.post("/api/agent/approval")
    async def api_agent_approval(decision: ApprovalDecisionRequest) -> dict[str, Any]:
        original = pending_approvals.pop(decision.approval_id, None)
        if not decision.approved:
            return {
                "reply": f"Action cancelled ({decision.reason or 'denied by user'}).",
                "tool_calls": [
                    {
                        "id": decision.approval_id,
                        "name": "workspace.action",
                        "status": "denied",
                        "output": decision.reason or "Denied by user",
                    }
                ],
            }
        if original is None:
            return {"reply": "Approval request expired or not found.", "tool_calls": []}
        approved_req = original.model_copy(
            update={"agent_mode": "action", "permission_level": "trusted"}
        )
        return await _run_pi_turn(approved_req)

    @app.websocket("/ws/v1/voice")
    async def voice_ws(ws: WebSocket) -> None:
        nonlocal local_controller, local_controller_trace_version
        await ws.accept()
        ws_id = id(ws)
        session_id = "default"
        role = "controller"
        audio_mode = "ws_pcm"
        controller_trace_version = 0
        output_device: int | str | None = None
        tts_queue: asyncio.Queue[EventEnvelope] = asyncio.Queue(maxsize=64)
        trace_ids: deque[str] = deque(maxlen=8)
        local_mic_queue: asyncio.Queue[tuple[np.ndarray, float, float, float]] = asyncio.Queue(maxsize=64)
        tts_seq = 0
        frame_counter = 0
        utterance_id = ""
        endpoint_info: dict[str, Any] = {}

        def pi_time(event: EventEnvelope) -> float:
            value = event.payload.get("at_ms")
            if type(value) in (float, int) and trace_ms() - 60_000 < value < trace_ms() + 1000:
                return value
            return event.timestamp_ms
        push_to_talk = False
        last_speech_pts_ms = 0.0
        weak_speech_until_ms = 0.0
        last_partial = ""
        prepare_first_clause = False
        listener_mode = os.getenv("VOICE_AGENT_LISTENER", "off")
        listener: Listener | None = None

        def stop_cue() -> None:
            if listener and local_controller == (ws_id, session_id):
                cur = daemon.current_cursor()
                if cur.mode != "idle" and cur.generation_id.startswith("listener:"):
                    daemon.cancel(CUE_TAG)

        preview_id = preview_text = ""
        barge_in_cancelled = False
        playback_overlap = False
        partial_barge_stop: tuple[float, str] | None = None
        last_traced_speech: tuple[str, float, bool] | None = None
        completion_probability = 0.0
        shared_tail = None
        smart_turn_audio = bytearray()
        smart_turn_probability: float | None = None
        turn_cfg = runtime.config.get("turn_manager", {})
        end_threshold = float(turn_cfg.get("eot_probability_threshold", 0.72))
        normal_timeout_ms = float(turn_cfg.get("normal_silence_timeout_ms", 600))
        conservative_timeout_ms = float(turn_cfg.get("conservative_silence_timeout_ms", 1100))
        incomplete_timeout_ms = float(turn_cfg.get("incomplete_silence_timeout_ms", conservative_timeout_ms))
        send_lock = asyncio.Lock()
        loop = asyncio.get_running_loop()

        async def send_json_event(event: EventEnvelope, *, mirror_observers: bool = True) -> None:
            if audio_mode == "local_device" and event.type in (
                "asr.partial", "asr.final", "vad.start", "vad.end", "error", "playback.cursor", "tts.chunk",
            ) and (recording := daemon.interruption_recording):
                data = dict(type=event.type, component="backend", voice_session_id=session_id,
                            generation_id=event.generation_id, payload=event.payload)
                if event.type.startswith(("vad.", "asr.")):
                    data.update(trace_id=utterance_id, frame_id=frame_counter)
                if event.type == "asr.final":
                    data.update(trace_id=event.event_id, audio_end_ms=(
                        daemon.capture_timestamp_ms(last_speech_pts_ms) - recording.wall_ms))
                recording.push("event", data)
            async with send_lock:
                await ws.send_text(event.model_dump_json())
            if mirror_observers and role == "controller":
                await broadcast_to_observers(event)

        async def send_tts_pair(event: EventEnvelope, frame_bytes: bytes) -> None:
            async with send_lock:
                await ws.send_text(event.model_dump_json())
                await ws.send_bytes(frame_bytes)
            if role == "controller":
                await broadcast_to_observers(event)

        async def finish_utterance(endpoint_ms: float, *, manual: bool = False) -> None:
            nonlocal last_traced_speech, preview_id, preview_text
            sess = runtime.get_session(session_id)
            sess.in_speech = False
            if audio_mode == "local_device":
                record_event("asr.finalize", "asr", trace_id=utterance_id, audio_start_pts_ms=sess.speech_start_pts_ms,
                             audio_end_pts_ms=last_speech_pts_ms, voice_session_id=session_id)
            try:
                finalize_ms = trace_ms()
                if runtime.asr.asr_engine == "qwen3_gguf":
                    final_out = await asyncio.to_thread(runtime.asr.finalize_utterance, session_id)
                    if runtime.sessions.get(session_id) is not sess:
                        return
                else:
                    final_out = runtime.asr.finalize_utterance(session_id)
            except Exception as exc:
                if audio_mode == "local_device":
                    record_event("asr.error", "asr", operation="finalize", error_type=type(exc).__name__)
                raise
            final_ms = trace_ms()
            if listener and listener.text.strip() != final_out.partial_text.strip():
                stop_cue()
            if preview_text != final_out.partial_text.strip():
                preview_id = ""
            preview_text = ""
            if final_out.partial_text or audio_mode == "local_device":
                event = make_event(
                    "asr.final",
                    session_id,
                    {
                        "text": final_out.partial_text,
                        "audio_start_pts_ms": sess.speech_start_pts_ms,
                        "audio_end_pts_ms": last_speech_pts_ms,
                        "compute_ms": round(final_out.compute_time_ms, 2),
                        "model_id": runtime.active_ids.get("asr", "asr-base-default"),
                    },
                )
                if (latency_listeners or daemon.interruption_recording) and audio_mode == "local_device":
                    if utterance_id:
                        event.event_id = utterance_id
                    trace_id = event.event_id
                    if controller_trace_version:
                        trace_ids.append(trace_id)
                        event.payload["trace_id"] = trace_id
                    trace_latency(trace_id, "speech_end", daemon.capture_timestamp_ms(last_speech_pts_ms),
                                  sessionId=session_id, asr=event.payload["model_id"],
                                  piTraceVersion=controller_trace_version)
                    trace_latency(trace_id, "endpoint", endpoint_ms, **({"reason": "ptt"} if manual else endpoint_info))
                    trace_latency(trace_id, "asr_final", final_ms, finalizeMs=finalize_ms,
                                  reused=bool(final_out.partial_text and not final_out.decoded))
                    onset = daemon.capture_timestamp_ms(sess.speech_start_pts_ms)
                    overlapped = playback_overlap or partial_barge_stop is not None
                    last_traced_speech = (trace_id, onset, overlapped)
                    if overlapped:
                        trace_latency(trace_id, "barge_start", onset)
                        if recording := daemon.interruption_recording:
                            recording.push("event", dict(type="barge_start", component="backend", trace_id=trace_id),
                                           recording.origin + (onset - recording.wall_ms) / 1000)
                    if partial_barge_stop is not None:
                        stopped_ms, generation_id = partial_barge_stop
                        trace_latency(trace_id, "barge_stop", stopped_ms, generationId=generation_id, code="partial")
                        if recording := daemon.interruption_recording:
                            recording.push("event", dict(type="barge_stop", component="backend", trace_id=trace_id,
                                                         generation_id=generation_id, trigger="partial"),
                                           recording.origin + (stopped_ms - recording.wall_ms) / 1000)
                    if not final_out.partial_text.strip():
                        trace_latency(trace_id, "error", event.timestamp_ms, code="empty_asr")
                await send_json_event(event)

        async def ingest_mic_pcm(
            pcm16: np.ndarray, pts_ms: float, rms_db: float | None = None, queued_ms: float | None = None
        ) -> None:
            nonlocal frame_counter, last_speech_pts_ms, last_partial, barge_in_cancelled, weak_speech_until_ms
            nonlocal playback_overlap, partial_barge_stop
            nonlocal completion_probability, smart_turn_probability
            nonlocal shared_tail
            nonlocal utterance_id, endpoint_info
            nonlocal preview_id, preview_text
            dequeued_ms = trace_ms()
            frame_counter += 1
            sess = runtime.get_session(session_id)
            if audio_mode == "local_device":
                cur = daemon.current_cursor()
                cue_active = listener is not None and cur.generation_id.startswith("listener:")
                sess.assistant_speaking = not cue_active and cur.mode in ("playing", "ducked")
                if sess.in_speech and sess.assistant_speaking:
                    playback_overlap = True

            vad_started = trace_ms()
            vad_prob = runtime.vad.score_frame(pcm16)
            vad_ms = trace_ms() - vad_started
            recording = daemon.interruption_recording if audio_mode == "local_device" else None
            vad_event_kind = "ongoing"
            silence_ms = pts_ms - last_speech_pts_ms
            speech_frame = vad_prob > runtime.vad_end_threshold
            if runtime.turn_strategy == "smart_turn" and (sess.in_speech or vad_prob >= runtime.vad_start_threshold):
                if not sess.in_speech:
                    smart_turn_audio.clear()
                smart_turn_audio.extend(pcm16.astype("<i2", copy=False).tobytes())
                del smart_turn_audio[:max(0, len(smart_turn_audio) - 2 * SMART_TURN_SAMPLES)]
            timeout_ms = 650.0
            reason = "fixed"
            completion_used = False
            if audio_mode == "local_device" and runtime.turn_strategy in ("adapter", "hybrid", "smart_turn"):
                if runtime.asr.active_backend == "unloaded":
                    completion_used = True
                    reason = "adapter_fixture"
                    # Keep the unit-test adapter harness when no ASR model weights are loaded.
                    timeout_ms = 160 if completion_probability >= end_threshold else conservative_timeout_ms
                elif runtime.turn_strategy == "smart_turn":
                    reason = "smart_turn"
                    timeout_ms = conservative_timeout_ms
                    if sess.in_speech and not speech_frame and not push_to_talk and silence_ms >= normal_timeout_ms:
                        if smart_turn_probability is None and runtime.smart_turn is not None:
                            try:
                                smart_turn_probability = await asyncio.to_thread(
                                    runtime.smart_turn.predict_completion, bytes(smart_turn_audio),
                                )
                            except Exception:
                                logging.getLogger(__name__).exception("Smart Turn inference failed")
                                smart_turn_probability = 0.0
                        if smart_turn_probability is not None and smart_turn_probability > 0.5:
                            timeout_ms = normal_timeout_ms
                elif not last_partial or _looks_incomplete(last_partial):
                    reason = "incomplete" if last_partial else "no_partial"
                    timeout_ms = conservative_timeout_ms
                    if runtime.turn_strategy == "hybrid" and re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", last_partial):
                        timeout_ms = incomplete_timeout_ms
                elif runtime.turn_strategy == "adapter" and completion_probability >= end_threshold:
                    reason = "adapter"
                    completion_used = True
                    timeout_ms = 160
                else:
                    reason = "after_barge" if barge_in_cancelled else "normal"
                    completion_used = runtime.turn_strategy == "adapter"
                    # Playback is already off, so allow a pause before the user's correction or follow-up.
                    timeout_ms = max(normal_timeout_ms, 760) if barge_in_cancelled else normal_timeout_ms
                    if runtime.turn_strategy == "hybrid" and sess.in_speech and not speech_frame:
                        # A weak onset can precede the next voiced frame. Never move the measured speech tail.
                        if 0 < runtime.vad_end_threshold / 2 <= vad_prob:
                            weak_speech_until_ms = silence_ms + 200
                        grace_ms = min(weak_speech_until_ms, conservative_timeout_ms)
                        if (
                            shared_tail is not None and reason == "normal" and not playback_overlap
                            and not push_to_talk and not sess.assistant_speaking
                            and shared_tail.text == last_partial.strip()
                        ):
                            if shared_tail.may_continue():
                                reason, timeout_ms = "shared_hold", max(timeout_ms, incomplete_timeout_ms)
                            elif max(480, grace_ms) <= silence_ms and timeout_ms > 480 and shared_tail.ready():
                                reason, timeout_ms = "shared_tail", 480
                        if grace_ms > timeout_ms:
                            reason, timeout_ms = "possible_resume", grace_ms
            starting = not sess.in_speech and vad_prob >= runtime.vad_start_threshold
            if starting:
                if listener:
                    stop_cue()
                    listener.begin()
                utterance_id = uuid4().hex
                preview_id = preview_text = ""
            frame_trace = utterance_id if starting or sess.in_speech else None
            silent = sess.in_speech and not speech_frame
            if not silent:
                weak_speech_until_ms = 0.0
            ending = silent and not push_to_talk and silence_ms + 1e-6 >= timeout_ms
            if recording:
                record_event("vad.frame", "vad", voice_session_id=session_id, frame_id=frame_counter,
                             trace_id=frame_trace, pts_ms=pts_ms, audio_end_epoch_ms=daemon.capture_timestamp_ms(pts_ms),
                             probability=float(vad_prob), playback=sess.assistant_speaking, rms_db=rms_db,
                             voiced=bool(starting or speech_frame), queued_ms=queued_ms, dequeued_ms=dequeued_ms,
                             vad_compute_ms=vad_ms, silence_ms=silence_ms if silent else 0)
            if silent and (recording or ending):
                endpoint_info = dict(strategy=runtime.turn_strategy, reason="ptt" if push_to_talk else reason,
                                     timeoutMs=timeout_ms, silenceMs=silence_ms,
                                     frameMs=daemon.capture_timestamp_ms(pts_ms), dequeuedMs=dequeued_ms,
                                     queuedMs=queued_ms, vadMs=vad_ms, completionUsed=completion_used,
                                     completion=float(completion_probability))
                if recording:
                    record_event("turn.decision", "turn", frame_id=frame_counter, trace_id=frame_trace,
                                 pts_ms=pts_ms, decision="endpoint" if ending else "wait",
                                 partial=last_partial, smart_turn=smart_turn_probability, **endpoint_info)
            if starting:
                shared_tail = SharedTail() if audio_mode == "local_device" and shared_tail_enabled() else None
                sess.in_speech = True
                sess.speech_start_pts_ms = pts_ms
                last_speech_pts_ms = pts_ms
                last_partial = ""
                barge_in_cancelled = False
                playback_overlap = sess.assistant_speaking
                partial_barge_stop = None
                completion_probability = 0.0
                smart_turn_probability = None
                speech_frame = True
                runtime.turn_adapter.reset_state(session_id)
                vad_event_kind = "start"
                preroll_ms = runtime.asr.begin_realtime_utterance(session_id)
                await send_json_event(
                    make_event(
                        "vad.start",
                        session_id,
                        {
                            "vad_prob": round(vad_prob, 4),
                            "speech_start_pts_ms": pts_ms,
                            "preroll_included_ms": preroll_ms,
                        },
                    )
                )
            elif sess.in_speech and speech_frame:
                last_speech_pts_ms = pts_ms
                smart_turn_probability = None
            elif ending:
                endpoint_ms = trace_ms()
                vad_event_kind = "end"
                await send_json_event(
                    make_event(
                        "vad.end",
                        session_id,
                        {
                            "vad_prob": round(vad_prob, 4),
                            "silence_start_pts_ms": last_speech_pts_ms,
                            **({"shared_tail": reason} if reason in ("shared_tail", "shared_hold") else {}),
                            "speech_duration_ms": round(last_speech_pts_ms - sess.speech_start_pts_ms, 1),
                            **({"smart_turn_probability": smart_turn_probability}
                               if smart_turn_probability is not None else {}),
                        },
                    )
                )
                await finish_utterance(endpoint_ms)

            if audio_mode == "local_device" and daemon.interruption_recording:
                record_event("asr.input", "asr", trace_id=frame_trace, frame_id=frame_counter, voice_session_id=session_id, pts_ms=pts_ms,
                             audio_end_epoch_ms=daemon.capture_timestamp_ms(pts_ms),
                             frames=len(pcm16), rate=16000, in_speech=sess.in_speech,
                             voiced=speech_frame and sess.in_speech)
            try:
                asr_start = trace_ms()
                asr_out = runtime.asr.process_chunk(
                    session_id, pcm16, is_speech=sess.in_speech, extract_features=True,
                    realtime=True, speech_frame=speech_frame and sess.in_speech,
                )
            except Exception as exc:
                if audio_mode == "local_device":
                    record_event("asr.error", "asr", operation="process_chunk", pts_ms=pts_ms,
                                 error_type=type(exc).__name__)
                raise
            if audio_mode == "local_device" and daemon.interruption_recording and asr_out.decoded:
                record_event("asr.decode", "asr", voice_session_id=session_id, pts_ms=pts_ms,
                             frame_id=frame_counter, trace_id=frame_trace, start_ms=asr_start, end_ms=trace_ms(),
                             incomplete=_looks_incomplete(asr_out.partial_text),
                             audio_start_pts_ms=sess.speech_start_pts_ms,
                             text=asr_out.partial_text, compute_ms=asr_out.compute_time_ms)
            last_partial = asr_out.partial_text if sess.in_speech else ""
            if shared_tail is not None and sess.in_speech:
                shared_tail.observe(asr_out, speech_frame, pcm16.size / 16)
            if listener and sess.in_speech and local_controller == (ws_id, session_id):
                # SenseVoice can repeat the previous text until its next decode, even during silence.
                if speech_frame:
                    listener.fresh = False
                if asr_out.decoded:
                    listener.fresh = True
                eligible = (
                    not push_to_talk and not playback_overlap and not barge_in_cancelled
                    and last_speech_pts_ms - sess.speech_start_pts_ms >= 2000
                    and (not silent or vad_prob < runtime.vad_end_threshold / 2)
                    and (queued_ms is None or trace_ms() - queued_ms < 100)
                )
                decision = listener.observe(last_partial, pts_ms, silence_ms if silent else 0, eligible,
                                            covered=listener.fresh and asr_out.covers_voice)
                if decision:
                    stage, action = decision
                    queued = False
                    cut_short = False
                    if stage == "withdraw":
                        cursor = daemon.current_cursor()
                        cut_short = cursor.generation_id == f"listener:{utterance_id}" and cursor.mode != "idle"
                        stop_cue()
                    elif listener_mode == "play" and listener.engine is runtime.active_tts:
                        queued = listener.play(action, daemon, output_device, utterance_id)
                    trace_latency(utterance_id, f"listener_{stage}", trace_ms(), action=action,
                                  ptsMs=pts_ms, silenceMs=silence_ms if silent else 0, queued=queued,
                                  cutShort=cut_short)
            if prepare_first_clause and sess.in_speech:
                # Keep the real endpoint unchanged. Resuming speech or revising
                # the transcript invalidates the speculative audio.
                preview_delay = 100 if runtime.asr.asr_engine == "qwen3_gguf" else 140
                eligible = (
                    silent and not push_to_talk and silence_ms >= preview_delay and reason == "normal"
                    and not playback_overlap and runtime.asr.asr_engine in ("sensevoice", "qwen3_gguf")
                    and asr_out.covers_voice
                    and runtime.tts_engine in ("melo", "qwen3_trt") and not _looks_incomplete(last_partial)
                )
                candidate = last_partial.strip() if eligible else ""
                if candidate != preview_text:
                    preview_text = candidate
                    preview_id = uuid4().hex if candidate else ""
                    await send_json_event(make_event("asr.preview", session_id, {
                        "text": candidate, "preview_id": preview_id,
                    }), mirror_observers=False)
            if last_partial and asr_out.partial_stability is not None and runtime.asr.active_backend != "unloaded":
                await send_json_event(
                    make_event(
                        "asr.partial",
                        session_id,
                        {
                            "text": last_partial,
                            "stability": round(asr_out.partial_stability, 3),
                            "audio_pts_ms": pts_ms,
                            "speech_duration_ms": round(last_speech_pts_ms - sess.speech_start_pts_ms, 1),
                            "compute_ms": round(asr_out.compute_time_ms, 2),
                        },
                    )
                )
            if asr_out.encoder_taps is not None:
                pred = runtime.turn_adapter.step(
                    session_id,
                    asr_out.encoder_taps,
                    assistant_speaking=sess.assistant_speaking,
                )
                completion_probability = pred.p_completion
                if recording:
                    record_event("turn.prediction", "turn", frame_id=frame_counter, trace_id=frame_trace, pts_ms=pts_ms,
                                 p_completion=float(pred.p_completion), p_floor_taking=float(pred.p_floor_taking),
                                 p_non_floor_feedback=float(pred.p_non_floor_feedback),
                                 feature_source=asr_out.feature_source, step_ms=float(pred.inference_time_ms))
                await send_json_event(
                    make_event(
                        "turn.prediction",
                        session_id,
                        {
                            "p_completion": round(pred.p_completion, 4),
                            "p_floor_taking": round(pred.p_floor_taking, 4),
                            "p_non_floor_feedback": round(pred.p_non_floor_feedback, 4),
                            "assistant_speaking": sess.assistant_speaking,
                            "adapter_version": pred.adapter_version,
                            "feature_source": asr_out.feature_source,
                            "feature_dim": int(asr_out.encoder_taps.shape[-1]),
                            "step_ms": round(pred.inference_time_ms, 3),
                        },
                    )
                )

            # Broadcast high-frequency oscilloscope telemetry to observers (and local_device controller).
            if observers or audio_mode == "local_device":
                mic_db = (
                    rms_db
                    if rms_db is not None
                    else compute_rms_db(pcm16.astype(np.float32) / 32768.0)
                )
                _, spk_db = daemon.last_levels
                vad_state_evt = make_event(
                    "vad.state",
                    session_id,
                    {
                        "is_speech": sess.in_speech,
                        "vad_prob": round(vad_prob, 4),
                        "pts_ms": pts_ms,
                        "event": vad_event_kind,
                    },
                )
                await broadcast_to_observers(vad_state_evt)
                if frame_counter % 3 == 0:
                    lvl_evt = make_event(
                        "audio.level",
                        session_id,
                        {
                            "mic_rms_db": mic_db,
                            "spk_rms_db": spk_db,
                            "aec_active": audio_mode == "local_device" and daemon.aec_active,
                        },
                    )
                    await broadcast_to_observers(lvl_evt)
                    if audio_mode == "local_device":
                        await send_json_event(lvl_evt, mirror_observers=False)

        async def run_tts_request(
            envelope: EventEnvelope, draft: tuple[TTSChunk, AsyncIterator[TTSChunk]] | None = None,
        ) -> None:
            nonlocal tts_seq
            payload = envelope.payload
            text = str(payload.get("text", ""))
            sentence_index = int(payload.get("sentence_index", 0))
            char_start = int(payload.get("char_start", 0))
            generation_tag = int(payload.get("generation_tag", 0))
            speaker = str(payload.get("speaker_profile", "default"))
            trace_id = payload.get("trace_id")
            first_chunk = True
            if runtime.is_generation_cancelled(envelope.session_id, generation_tag):
                return
            cancel_event = runtime.register_tts_generation(envelope.session_id, generation_tag)

            try:
                if trace_id:
                    trace_latency(trace_id, "tts_started", trace_ms(), segment=sentence_index,
                                  tts=runtime.active_ids.get("tts"))
                engine = runtime.active_tts
                if draft is not None:
                    chunk, stream = draft
                else:
                    stream = engine.synthesize_stream(
                        text, base_char_start=char_start, speaker_profile=speaker, cancel_event=cancel_event,
                    )
                    chunk = await anext(stream, None)
                while chunk is not None:
                    if cancel_event.is_set():
                        return
                    if trace_id and first_chunk:
                        trace_latency(trace_id, "tts_chunk", trace_ms(), segment=sentence_index)
                        first_chunk = False
                    tts_seq += 1
                    meta_evt = make_event(
                        "tts.chunk",
                        envelope.session_id,
                        {
                            "sentence_index": sentence_index,
                            "chunk_index": chunk.chunk_index,
                            "char_start": chunk.char_start,
                            "char_end": chunk.char_end,
                            "duration_ms": round(chunk.duration_ms, 2),
                            "ttfa_ms": round(chunk.ttfa_ms, 2),
                            **({"prepared": True} if draft is not None else {}),
                            "generation_tag": generation_tag,
                            "sample_rate": chunk.sample_rate,
                        },
                        turn_id=envelope.turn_id,
                        generation_id=envelope.generation_id,
                    )
                    if audio_mode == "local_device":
                        if local_controller != (ws_id, session_id):
                            return
                        if chunk.chunk_index == 0:
                            stop_cue()
                        cursor = daemon.enqueue_tts_pcm24k(
                            chunk.pcm16,
                            turn_id=envelope.turn_id or "",
                            generation_id=envelope.generation_id or "",
                            generation_tag=generation_tag,
                            char_start=chunk.char_start,
                            char_end=chunk.char_end,
                            sample_rate=chunk.sample_rate,
                            output_device=output_device,
                            sentence_index=sentence_index,
                            trace_id=trace_id,
                        )
                        if trace_id and chunk.chunk_index == 0:
                            trace_latency(trace_id, "audio_queued", trace_ms(), segment=sentence_index)
                        sess = runtime.get_session(envelope.session_id)
                        sess.assistant_speaking = cursor.mode in ("playing", "ducked")
                        await send_json_event(meta_evt)
                        await send_json_event(_cursor_event(envelope.session_id, cursor))
                    else:
                        frame_bytes = encode_audio_frame(
                            stream_kind=StreamKind.TTS_OUTPUT,
                            seq=tts_seq,
                            pts_ms=0.0,
                            sample_rate=chunk.sample_rate,
                            generation_tag=generation_tag,
                            pcm16=chunk.pcm16,
                        )
                        await send_tts_pair(meta_evt, frame_bytes)
                    if cancel_event.is_set():
                        return
                    chunk = await anext(stream, None)
            except Exception as exc:
                if trace_id:
                    trace_latency(trace_id, "error", trace_ms(), segment=sentence_index, code="tts_error")
                err_evt = make_event(
                    "error",
                    envelope.session_id,
                    {
                        "module": "tts",
                        "code": "TTS_SYNTHESIS_ERROR",
                        "message": str(exc),
                        "recoverable": True,
                        "fallback_action": "text_only",
                    },
                    turn_id=envelope.turn_id,
                    generation_id=envelope.generation_id,
                )
                await send_json_event(err_evt)
            finally:
                if runtime.is_generation_cancelled(envelope.session_id, generation_tag):
                    runtime.finish_tts_generation(envelope.session_id, generation_tag)

        async def tts_worker() -> None:
            while True:
                envelope = await tts_queue.get()
                try:
                    while envelope.type == "tts.prepare":
                        key = envelope.payload.get("preview_id")
                        engine = runtime.active_tts
                        if not key or key != preview_id or engine is None:
                            break
                        clause = envelope.payload["text"]
                        # Prime one chunk without touching the playback cursor. A suspended
                        # TensorRT iterator owns its CUDA stream until explicitly closed.
                        async with aclosing(engine.synthesize_stream(clause)) as stream:
                            try:
                                first = await anext(stream, None)
                            except Exception:
                                logging.getLogger(__name__).warning("TTS preparation failed; retrying on commit")
                                break
                            if first is None or key != preview_id:
                                break
                            try:
                                request = await asyncio.wait_for(tts_queue.get(), timeout=2)
                            except TimeoutError:
                                break
                            tts_queue.task_done()
                            envelope = request
                            payload = request.payload
                            if (request.type == "tts.synthesize" and key == preview_id and not preview_text
                                    and engine is runtime.active_tts and clause == payload.get("text")
                                    and payload.get("sentence_index", 0) == 0 and payload.get("char_start", 0) == 0
                                    and payload.get("speaker_profile", "default") == "default"):
                                await run_tts_request(request, (first, stream))
                                break
                    else:
                        await run_tts_request(envelope)
                finally:
                    tts_queue.task_done()

        async def local_mic_worker() -> None:
            failed = False
            while True:
                pcm16, pts_ms, rms_db, queued_ms = await local_mic_queue.get()
                try:
                    if not failed and local_controller == (ws_id, session_id):
                        await ingest_mic_pcm(pcm16, pts_ms, rms_db, queued_ms)
                except Exception:
                    if runtime.asr.asr_engine != "qwen3_gguf":
                        raise
                    logging.getLogger(__name__).exception("All-Qwen microphone processing stopped")
                    failed = True
                    daemon.stop_capture()
                    daemon.cancel()
                    await send_json_event(make_event("error", session_id, {
                        "module": "asr", "code": "LOCAL_QWEN_INPUT_FAILED",
                        "message": "全 Qwen 收音处理失败，请检查设备与显存后重新启动通话。",
                        "recoverable": False, "fallback_action": "none",
                    }))
                finally:
                    local_mic_queue.task_done()

        async def cursor_sync_worker() -> None:
            last_key: tuple[str, int, str] | None = None
            while True:
                await asyncio.sleep(0.08)
                if local_controller != (ws_id, session_id):
                    continue
                for trace_id, segment, onset_ms in daemon.take_trace_onsets():
                    trace_latency(trace_id, "audio_out", onset_ms, segment=segment)
                cur = daemon.current_cursor()
                if listener and cur.generation_id.startswith("listener:"):
                    continue
                key = (cur.mode, cur.played_char_index, cur.generation_id)
                if key == last_key:
                    continue
                last_key = key
                sess = runtime.get_session(session_id)
                sess.assistant_speaking = cur.mode in ("playing", "ducked")
                await send_json_event(_cursor_event(session_id, cur))

        def _on_hardware_mic_frame(pcm16: np.ndarray, pts_ms: float, rms_db: float) -> None:
            def _push() -> None:
                if local_mic_queue.full():
                    try:
                        discarded, discarded_pts, _, _ = local_mic_queue.get_nowait()
                        local_mic_queue.task_done()
                        record_event("audio.dropped", "asr", pts_ms=discarded_pts,
                                     frames=len(discarded), reason="mic_queue_full")
                    except asyncio.QueueEmpty:
                        pass
                try:
                    local_mic_queue.put_nowait((pcm16, pts_ms, rms_db, trace_ms()))
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_push)

        tts_worker_task = asyncio.create_task(tts_worker())
        mic_worker_task = asyncio.create_task(local_mic_worker())
        cursor_worker_task = asyncio.create_task(cursor_sync_worker())

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("bytes") is not None:
                    if role == "observer":
                        continue
                    try:
                        frame = decode_audio_frame(msg["bytes"])
                    except ValueError as exc:
                        await send_json_event(
                            make_event(
                                "error",
                                session_id,
                                {
                                    "module": "protocol",
                                    "code": "INVALID_BINARY_FRAME",
                                    "message": str(exc),
                                    "recoverable": True,
                                    "fallback_action": "none",
                                },
                            )
                        )
                        continue

                    if frame.stream_kind != StreamKind.MIC_INPUT or (
                        audio_mode == "local_device" and local_controller != (ws_id, session_id)
                    ):
                        continue
                    pcm16 = frame.pcm16
                    if daemon.headless and audio_mode == "local_device":
                        pcm = daemon._apply_aec_attenuation(pcm16.astype(np.float32) / 32768.0)
                        pcm16 = np.clip(np.round(pcm * 32768.0), -32768, 32767).astype(np.int16)
                    await ingest_mic_pcm(pcm16, frame.pts_ms)

                elif msg.get("text") is not None:
                    try:
                        envelope = EventEnvelope.model_validate(json.loads(msg["text"]))
                    except Exception as exc:
                        await send_json_event(
                            make_event(
                                "error",
                                session_id,
                                {
                                    "module": "protocol",
                                    "code": "INVALID_EVENT_JSON",
                                    "message": str(exc),
                                    "recoverable": True,
                                    "fallback_action": "none",
                                },
                            )
                        )
                        continue

                    session_id = envelope.session_id
                    if envelope.type == "latency.sync" and local_controller == (ws_id, session_id):
                        started = envelope.payload.get("started")
                        if isinstance(started, (float, int)) and 0 <= started < 1e13:
                            await send_json_event(make_event("latency.sync", session_id, {
                                "started": started, "server": trace_ms(),
                            }), mirror_observers=False)
                        continue
                    if envelope.type == "session.init":
                        stop_cue()
                        new_role = str(envelope.payload.get("role", "controller"))
                        role = "observer" if new_role == "observer" else "controller"
                        if role == "observer":
                            observers[ws_id] = (ws, send_lock)
                            await send_json_event(
                                _gpu_snapshot_event(session_id), mirror_observers=False
                            )
                            continue

                        observers.pop(ws_id, None)
                        audio_mode = (
                            "local_device"
                            if envelope.payload.get("audio_mode") == "local_device"
                            else "ws_pcm"
                        )
                        controller_trace_version = int(envelope.payload.get("latency_trace_version") == 1)
                        prepare_first_clause = audio_mode == "local_device" and envelope.payload.get("prepare_first_clause") is True
                        preview_id = preview_text = ""
                        output_device = envelope.payload.get("output_device")
                        if audio_mode == "local_device":
                            if dictation.active:
                                await ws.close(code=1013, reason="Microphone is recording dictation")
                                return
                            if local_controller is not None and local_controller != (ws_id, session_id):
                                daemon.stop_capture()
                                daemon.cancel()
                                runtime.reset_session(local_controller[1])
                            local_controller = (ws_id, session_id)
                            local_controller_trace_version = controller_trace_version
                            daemon.set_playback_profile(envelope.payload.get("playback_profile"), output_device)
                            record_event("session.init", "controller", output_device=output_device,
                                         headphones=daemon.headphones, session_id_requested=session_id)
                        if envelope.payload.get("turn_strategy"):
                            try:
                                runtime.set_turn_strategy(str(envelope.payload["turn_strategy"]))
                            except ValueError:
                                pass
                        if envelope.payload.get("asr_engine"):
                            try:
                                await asyncio.to_thread(
                                    runtime.set_asr_engine, str(envelope.payload["asr_engine"])
                                )
                            except ValueError:
                                pass
                        if envelope.payload.get("tts_engine"):
                            try:
                                async with model_op_lock:
                                    await asyncio.to_thread(runtime.set_tts_engine, str(envelope.payload["tts_engine"]))
                            except ValueError:
                                pass
                        if prepare_first_clause and listener_mode in ("shadow", "play"):
                            listener = listener or Listener()
                            listener.begin()
                            if listener_mode == "play" and daemon.headphones and runtime.tts_engine in ("melo", "qwen3_trt"):
                                async with model_op_lock:
                                    await listener.prepare(runtime.active_tts)
                        else:
                            listener = None
                        runtime.get_session(session_id)
                        await broadcast_to_observers(_gpu_snapshot_event(session_id))

                    elif role == "observer" or (
                        audio_mode == "local_device" and local_controller != (ws_id, session_id)
                    ):
                        continue

                    elif envelope.type == "session.reset":
                        if audio_mode == "local_device":
                            daemon.cancel()
                        runtime.reset_session(session_id)

                    elif envelope.type == "audio.control":
                        action = str(envelope.payload.get("action", ""))
                        record_event("audio.control", "controller", action=action,
                                     input_device=envelope.payload.get("input_device"), voice_session_id=session_id)
                        if action in ("start_mic", "ptt_down"):
                            push_to_talk = action == "ptt_down"
                            if not daemon.start_capture(
                                _on_hardware_mic_frame,
                                input_device=envelope.payload.get("input_device"),
                            ):
                                await send_json_event(make_event("error", session_id, {
                                    "module": "audio",
                                    "code": "AUDIO_INPUT_UNAVAILABLE",
                                    "message": "无法打开麦克风，请检查系统默认音频输入设备。",
                                    "recoverable": False,
                                    "fallback_action": "text_only",
                                }))
                                await ws.close(code=1011)
                                return
                        elif action in ("stop_mic", "ptt_up"):
                            stop_cue()
                            daemon.stop_capture()
                            # Capture callbacks posted before stop must reach ASR before finalizing.
                            await asyncio.sleep(0)
                            await local_mic_queue.join()
                            stop_cue()
                            sess = runtime.get_session(session_id)
                            if action == "ptt_up" and sess.in_speech:
                                await finish_utterance(trace_ms(), manual=True)
                            else:
                                sess.in_speech = False
                                runtime.asr.reset_state(session_id)
                            push_to_talk = False
                        elif action == "duck":
                            gain = float(envelope.payload.get("duck_gain", 0.15))
                            cur = daemon.duck(gain=gain)
                            runtime.get_session(session_id).assistant_speaking = cur.mode in (
                                "playing",
                                "ducked",
                            )
                            await send_json_event(_cursor_event(session_id, cur))
                        elif action == "pause":
                            cur = daemon.pause()
                            runtime.get_session(session_id).assistant_speaking = False
                            await send_json_event(_cursor_event(session_id, cur))
                        elif action == "resume":
                            cur = daemon.resume()
                            runtime.get_session(session_id).assistant_speaking = cur.mode in (
                                "playing",
                                "ducked",
                            )
                            await send_json_event(_cursor_event(session_id, cur))

                    elif envelope.type == "playback.ack":
                        sess = runtime.get_session(session_id)
                        pb_state = str(envelope.payload.get("playback_state", "idle"))
                        sess.assistant_speaking = pb_state in ("playing", "ducked")
                        await broadcast_to_observers(envelope)

                    elif envelope.type == "generation.cancel":
                        tag = int(envelope.payload.get("generation_tag", 0))
                        runtime.cancel_generation(session_id, tag)
                        is_partial_barge = runtime.get_session(session_id).in_speech and envelope.payload.get("reason") in (
                            "partial_interrupt_cue", "sustained_barge_in",
                        )
                        if is_partial_barge:
                            barge_in_cancelled = True
                        if audio_mode == "local_device":
                            cur = daemon.cancel(tag if tag > 0 else None)
                            record_event("generation.cancel", "controller", generation_id=envelope.generation_id,
                                         reason=envelope.payload.get("reason"), remaining_mode=cur.mode)
                            if (latency_listeners or daemon.interruption_recording) and local_controller == (ws_id, session_id) and tag > 0:
                                stopped_ms = trace_ms()
                                generation_id = envelope.generation_id or ""
                                if is_partial_barge and partial_barge_stop is None:
                                    partial_barge_stop = (stopped_ms, generation_id)
                                elif (last_traced_speech and
                                      envelope.payload.get("barge_in_trace_id") == last_traced_speech[0]):
                                    trace_id, onset, overlapped = last_traced_speech
                                    if not overlapped:
                                        trace_latency(trace_id, "barge_start", onset)
                                        if recording := daemon.interruption_recording:
                                            recording.push("event", dict(type="barge_start", component="backend", trace_id=trace_id),
                                                           recording.origin + (onset - recording.wall_ms) / 1000)
                                    trace_latency(trace_id, "barge_stop", stopped_ms, generationId=generation_id, code="final")
                                    record_event("barge_stop", "backend", trace_id=trace_id,
                                                 generation_id=generation_id, trigger="final")
                            runtime.get_session(session_id).assistant_speaking = cur.mode in (
                                "playing",
                                "ducked",
                            )
                            await send_json_event(_cursor_event(session_id, cur))
                        else:
                            await broadcast_to_observers(envelope)

                    elif envelope.type == "model.switch":
                        try:
                            ckpt_id = envelope.payload.get("checkpoint_id")
                            target = str(envelope.payload.get("target", ""))
                            if ckpt_id:
                                runtime.activate_checkpoint(
                                    target,
                                    str(ckpt_id),
                                    checkpoint_path=envelope.payload.get("checkpoint_path"),
                                )
                            else:
                                runtime.switch_model(target, envelope.payload.get("checkpoint_path"))
                            await broadcast_to_observers(_gpu_snapshot_event(session_id))
                        except (ValueError, FileNotFoundError) as exc:
                            await send_json_event(
                                make_event(
                                    "error",
                                    session_id,
                                    {
                                        "module": "runtime",
                                        "code": "MODEL_SWITCH_ERROR",
                                        "message": str(exc),
                                        "recoverable": True,
                                        "fallback_action": "none",
                                    },
                                )
                            )

                    elif envelope.type == "latency.mark" and local_controller == (ws_id, session_id):
                        trace_id = envelope.payload.get("trace_id")
                        stage = envelope.payload.get("stage")
                        if trace_id in trace_ids and stage in (
                            "asr_received", "submitted", "llm_text", "tool", "finished", "ignored", "cancelled", "error",
                            "agent_start", "provider_request", "provider_headers", "first_text", "message_end", "tool_start",
                        ):
                            record_event("latency." + stage, "controller", trace_id=trace_id)
                            detail = {key: value for key, value in envelope.payload.items()
                                      if key in ("requestId", "toolId", "clockErrorMs", "status")
                                      and isinstance(value, (int, float)) and 0 <= value < 1e9}
                            model = envelope.payload.get("model")
                            if stage == "provider_request" and isinstance(model, str) and re.fullmatch(r"[\w./:@-]{1,160}", model):
                                detail["model"] = model
                            trace_latency(trace_id, stage, pi_time(envelope), **detail,
                                          **({"code": "agent_error"} if stage == "error" else {}))

                    elif envelope.type == "tts.prepare":
                        clause = envelope.payload.get("text")
                        if (prepare_first_clause and preview_text and preview_id == envelope.payload.get("preview_id")
                                and isinstance(clause, str) and 0 < len(clause) <= 64 and tts_queue.empty()):
                            tts_queue.put_nowait(envelope)

                    elif envelope.type == "tts.synthesize":
                        record_event("tts.queued", "tts", generation_id=envelope.generation_id,
                                     sentence_index=envelope.payload.get("sentence_index"))
                        trace_id = envelope.payload.get("trace_id")
                        if trace_id in trace_ids and local_controller == (ws_id, session_id):
                            segment = envelope.payload.get("sentence_index", 0)
                            trace_latency(trace_id, "tts_sent", pi_time(envelope), segment=segment,
                                          chars=len(str(envelope.payload.get("text", ""))),
                                          introOnly=envelope.payload.get("intro_only") is True)
                            trace_latency(trace_id, "tts_queued", trace_ms(), segment=segment, depth=tts_queue.qsize())
                            if tts_queue.full():
                                trace_latency(trace_id, "error", trace_ms(), segment=segment, code="tts_queue_full")
                        else:
                            envelope.payload.pop("trace_id", None)
                        if not tts_queue.full():
                            tts_queue.put_nowait(envelope)

        except WebSocketDisconnect:
            pass
        finally:
            observers.pop(ws_id, None)
            tts_worker_task.cancel()
            mic_worker_task.cancel()
            cursor_worker_task.cancel()
            if local_controller == (ws_id, session_id):
                local_controller = None
                daemon.stop_capture()
                daemon.cancel()
                daemon.headphones = False
            if role == "controller" and (local_controller is None or local_controller[1] != session_id):
                runtime.reset_session(session_id)

    # Serve built desktop renderer directly on 127.0.0.1 so Electron loads via secure same-origin HTTP.
    renderer_dist = Path(__file__).resolve().parent.parent / "apps" / "desktop" / "dist" / "renderer"
    if renderer_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(renderer_dist), html=True), name="desktop_ui")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("VOICE_AGENT_WS_HOST", "127.0.0.1")
    port = int(os.getenv("VOICE_AGENT_WS_PORT", "8765"))
    uvicorn.run("inference.server:app", host=host, port=port, reload=False)
