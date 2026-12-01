# VoiceAgent 语音模块问题记录（Bugs Log）

> **记录约定**：正文按语音流水线环节归类，每条须标注发现/记录日期（`YYYY-MM-DD`），并仅用**一句话通顺自然地描述现象**，不堆砌技术名词；详细的代码位置、排查过程与修复方案统一放在文末附录中供参考。后续遇到新问题均按此格式追加。

---

## 一、音频采集与播放（麦克风 / 扬声器与生命周期）

- **B01**（2026-12-01）｜切换语音模式时，前一个模式收尾较慢，会把刚打开的新录音误关掉，界面却还显示正在录音。
- **B02**（2026-12-01）｜电脑扬声器或耳机打开失败时，系统没有报错，界面仍然显示正在播报但实际听不到声音。
- **B03**（2026-12-01）｜扬声器输出没有适配电脑默认声卡的声道和采样率，导致换声音引擎或换设备时容易静音。
- **B04**（2026-12-01）｜直接关闭桌面应用窗口时，后台还没来得及取消录音或停掉语音服务，可能留下占着麦克风和显存的残留进程。

## 二、语音识别（ASR）

- **B05**（2026-12-01）｜启动语音服务时没有自动读取本地已下载好的识别模型，导致没联网时静默退化，识别不出来真话。
- **B11**（2026-12-01）｜说普通话时，识别出来的文字经常变成繁体字。
- **B12**（2026-12-01）｜日常说话经常识别不准，同音字容易写错，中英文夹杂的专业词还会被乱译成不相干的汉字。

## 三、语音合成（TTS）

- **B06**（2026-12-01）｜没有接入本地极速语音引擎，而拟真语音模型又没限制生成长度，导致要么发出单调蜂鸣声，要么等很久才开口甚至直接卡住。

## 四、回声消除（AEC 与防自激）

- **B07**（2026-12-01）｜电脑外放播报时，助手自己的声音被麦克风收进去后，还没来得及被当作回声过滤掉，就提前触发了打断，甚至把自己的话当成了用户新发的消息。
- **B13**（2026-12-01）｜戴耳机通话本身没有外放回声，但系统在播报时仍然会压低麦克风收音，还容易把识别偏掉的短词误当成助手回声忽略掉。

## 五、轮次控制与交互状态管理（判停、停播与双模式）

- **B08**（2026-12-01）｜只靠固定停顿时间判断用户有没有说完，说话中途稍微想一下就会被提前截断发出去。
- **B09**（2026-12-01）｜助手边生成边朗读时点击「停播」，只能停掉当前这几句，同一条回复后面新冒出来的文字又会重新开始朗读。
- **B10**（2026-12-01）｜语音输入和实时语音对话混在同一套逻辑里，没办法单纯录一段话填进输入框慢慢改。
- **B14**（2026-12-01）｜助手播报时插话说“停下”，声音只会暂时变小而不会立刻停播，往往要重复说第二遍才能打断，且停下后还会把“停下”当成新问题再回复一遍。
- **B15**（2026-12-01）｜每次说完话后要等较长停顿才确认结束，再加上整段重跑识别、大模型思考和整句语音合成串行等待，整体回应延迟明显偏长。

---

## 附录：原始技术排查与解决方案参考

| 编号 | 日期 | 关联代码位置 | 原始技术根因 | 解决方案 |
| :--- | :--- | :--- | :--- | :--- |
| **B01** | 2026-12-01 | `d:\pi\apps\pi-desktop\desktop-voice.ts`、`inference/server.py`、`inference/audio_io.py` | 实时模式断连后服务端 `finally` 异步执行，无条件调用全局单例 `daemon.stop_capture()`，覆盖了新启动的 `/v1/dictation/start` 录音。 | 为麦克风采集引入所有权令牌（capture owner token），只有当前持有者才允许停止采集；同时切换模式前确保旧连接完成清理。 |
| **B02** | 2026-12-01 | `inference/audio_io.py` (`enqueue_tts_pcm24k`) | `ensure_output_stream()` 打开声卡失败返回 `False` 时被忽略，音频仍入队且状态设为 `playing`。 | 检查 `ensure_output_stream()` 返回值，打开失败时保持 `idle` 并向上游显式推送错误事件与提示。 |
| **B03** | 2026-12-01 | `inference/audio_io.py` (`ensure_output_stream`) | 早期硬编码 `24000 Hz` 单声道输出，未适配 Realtek/Nahimic 原生采样率（`44100/48000 Hz`）与双声道，也未对 `MeloTTS (44.1kHz)` 与 `Qwen3 (24kHz)` 做动态重采样。 | 输出流优先按声卡原生采样率 + 双声道立体声打开（失败回退单声道），并按每个 `TTSChunk.sample_rate` 动态重采样至输出流采样率。 |
| **B04** | 2026-12-01 | `d:\pi\apps\pi-desktop\src-tauri\src\main.rs`、`desktop-voice.ts` | Tauri 退出时直接 `self.child.kill()`（Windows 硬杀），绕过 Node `exit` 清理回调，无法保证发 `/v1/dictation/cancel` 或销毁其拉起的 Python `uvicorn` 子进程。 | 在关闭窗口前向 Node Worker 发送优雅退出指令并等待清理，或使用 Windows Job Object 绑定子进程树随主进程一并回收。 |
| **B05** | 2026-12-01 | `inference/asr/nemotron_streaming.py`、`inference/model_hub.py` | 未默认解析 `models/hf_cache` 本地快照且未在 `huggingface_hub` 导入前设置 `HF_HUB_OFFLINE=1` / `local_files_only=True`，无代理或网络受限时静默回退为 `offline-spectral` 假占位文本。 | 抽离 `inference/model_hub.py` 统一解析本地快照并提前设离线环境变量，默认直接从本地磁盘加载 Whisper。 |
| **B06** | 2026-12-01 | `inference/tts/qwen3_tts.py`、`inference/tts/sherpa_onnx_tts.py`、`inference/runtime_manager.py` | `SherpaOnnxTTS` 未接入 `InferenceRuntimeManager`（旧 `fast` 引擎为 190Hz 正弦波）；`Qwen3-TTS` 开放式生成缺少 `max_new_tokens` 上限，在无 FlashAttention 下长句易阻塞 `tts_worker`。 | 接入 `SherpaOnnxTTS (melo)` 与 `Qwen3-TTS (qwen3)` 双引擎热切换，并为 `Qwen3-TTS` 增加按字数上限计算的 `max_new_tokens` 保护。 |
| **B07** | 2026-12-01 | `packages/pi-voice/src/voice-session.ts`、`inference/audio_io.py` | 播报期回声文本过滤只放在 `asr.final`，而 `vad.end` / `asr.partial` 会先一步触发 `evaluatePlaybackOrTurn()` 误判为短插话并打断播报。 | 收紧播报期能量门限 AEC，并统一在打断判定前记录播报参考文本（`echoReference`），确保回声不会提前打断或误提交为新消息。 |
| **B08** | 2026-12-01 | `inference/server.py` (`ingest_mic_pcm`) | 早期硬编码 `pts_ms - last_speech_pts_ms >= 650` 固定静音判停，`CausalTurnGRU` 算出的 `p_completion` 未参与服务端结束判定。 | 在 `adapter`/`hybrid` 策略下将 `p_completion` 阈值与保守静音超时接入服务端 `end_of_turn` 判定。 |
| **B09** | 2026-12-01 | `packages/pi-voice/src/voice-session.ts` (`stopSpeaking` / `onMessageUpdate`) | `stopSpeaking()` 清空 `activeGenerationId` 后，同一条回复后续到达的 `text_delta` 会重新触发 `prepareAssistantGeneration()` 继续播报。 | 增加单轮回复静音标志 `speechMutedForReply`，点击「停播」后置为 `true` 跳过本轮后续 delta，直到下一轮 `before_agent_start` 复位。 |
| **B10** | 2026-12-01 | `inference/dictation.py`、`d:\pi\apps\pi-desktop\desktop-voice.ts`、`src/main.tsx` | 原先按键说话与免提对话共用同一 `PiVoiceSessionController`，录音结束直接提交消息并触发播报。 | 拆分为独立听写接口（`/v1/dictation/*`，点按开始/结束将文字写入输入框 `draft`）与实时语音对话模式（`/ws/v1/voice` 全双工通话）。 |
| **B11** | 2026-12-01 | `inference/asr/nemotron_streaming.py` (`_run_hf_whisper_step`)、`packages/interaction/turn-manager.ts` | 本地回退加载的 `openai/whisper-base` 仅传入 `language="zh"`，Whisper 的 `<\|zh\|>` 词表混训了大量港台繁体字幕，未注入简体引导 prompt 也无繁简归一化后处理。 | 切换原生简体中英双语模型（如 Sherpa-ONNX `SenseVoice-Small` / `Paraformer-zh`），或为 Whisper 注入简体引导 prompt 并增加 `opencc` / `zhconv` 繁转简转换。 |
| **B12** | 2026-12-01 | `inference/asr/nemotron_streaming.py` (`process_chunk`)、`inference/server.py` (`ingest_mic_pcm`)、`inference/audio_io.py` | ① `whisper-base` (74M) 参数量过小且强制 `language="zh"`，同音字消歧弱，英文技术词（如 `encoder`）会被强行音译成汉字；② `process_chunk` 在非语音期也无条件把静音帧拼入 30s `buffer`，长前导静音严重干扰 Whisper 注意力，同时缺少真正的 300ms 预卷缓冲易切掉句首辅音；③ `48kHz→16kHz` 采用无抗混叠滤波的 `np.interp`。 | 升级为 `SenseVoice-Small`（或 `whisper-large-v3-turbo`）并加入技术热词；非语音期改为固定 300ms 环形预卷缓冲，仅在 `in_speech` 期间累积语音帧；重采样改用带抗混叠低通滤波的重采样器。 |
| **B13** | 2026-12-01 | `inference/audio_io.py` (`_apply_aec_attenuation`)、`packages/pi-voice/src/voice-session.ts` (`isAssistantEcho`) | 耳机场景无声学回声，但 `aec_enabled` 仍按 `mic_rms < spk_rms * 0.75` 将麦克风乘以 `0.08`（-22dB）压制起音；且 `isAssistantEcho` 在整篇助手长回复全文中做短子串 `includes` 匹配，起音被吃后的 1~2 字残词极易命中长文并触发 `resume` 恢复原音量。 | 增加耳机设备自动识别/模式开关（耳机模式下旁路软件能量门限与文本回声过滤）；外放模式下 `isAssistantEcho` 仅比对当前播放游标附近的局部已播窗口并提高最短字数阈值。 |
| **B14** | 2026-12-01 | `packages/pi-voice/src/voice-session.ts` (`handleBackendEvent` / `submitFinalUserTranscript`)、`packages/interaction/turn-manager.ts` | `vad.start` 仅触发 `duck(0.15)` 降音量，未监听 `asr.partial` 与 `turn.prediction` 做流式打断，必须等整句结束出 `asr.final` 才停播；且打断后仍无条件将“停下”提交给 LLM 发起新轮推理。 | 播报期接入流式 `asr.partial` 关键词与持续有效人声（如 >350ms）即时停播；对“停/停下/别说了”等纯控制词在本地直接中断播报与生成，不走 LLM 推理。 |
| **B15** | 2026-12-01 | `inference/server.py`、`inference/asr/nemotron_streaming.py`、`packages/pi-voice/src/voice-session.ts`、`packages/speech/tts-client.ts`、`inference/tts/qwen3_tts.py` | ① `_encoder_hook_outputs` 未按步清理且与 `causal_gru_best.pt` 训练特征失配，判停易退化至 `1100ms` 保守静音超时；② 尾音后整段重跑非流式 Whisper；③ LLM 对话可能带 thinking 耗时且 `SentenceBuffer` 需攒够首句标点 + 6 字尾部保留才吐首包；④ `voice-session.ts` 初始化时强制将 `tts_engine` 覆写为整句阻塞合成的 `qwen3` 而非低延迟 `melo`。 | 对齐 `causal_gru_acoustic_logmel` 特征将判停缩至 250~400ms；切换流式 ASR 消除尾音全量重跑；打通 `SpeculativeGenerationController` 预热 LLM、关闭对话态 thinking 并减小首句缓冲；实时模式默认采用 `melo` 或真正流式分块 TTS。 |
