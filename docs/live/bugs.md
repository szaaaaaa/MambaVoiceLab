# VoiceAgent 语音模块问题记录（Bugs Log）

> **记录约定**：正文按语音流水线环节归类，每条须标注发现/记录日期（`YYYY-MM-DD`），并仅用**一句话通顺自然地描述现象**，不堆砌技术名词；详细的代码位置、排查过程与修复方案统一放在文末附录中供参考。后续遇到新问题均按此格式追加。

---

## 一、音频采集与播放（麦克风 / 扬声器与生命周期）

- **B01**（2026-12-01）｜切换语音模式时，前一个模式收尾较慢，会把刚打开的新录音误关掉，界面却还显示正在录音。
- **B02**（2026-12-01）｜电脑扬声器或耳机打开失败时，系统没有报错，界面仍然显示正在播报但实际听不到声音。
- **B03**（2026-12-01）｜扬声器输出没有适配电脑默认声卡的声道和采样率，导致换声音引擎或换设备时容易静音。
- **B04**（2026-12-01）｜直接关闭桌面应用窗口时，后台还没来得及取消录音或停掉语音服务，可能留下占着麦克风和显存的残留进程。
- **B23**（2026-12-04）｜导入真人验收录音时，如果后面有一条文件缺失，已转换的录音会留在输出目录，补齐文件后也无法按原路径重试。
- **B27**（2026-12-06）｜打开个人录音工具后直接点击「回听整段」，已有录音也可能没有声音或提示。
- **B32**（2026-12-08）｜开启 Haru 后，说话没有得到可用回应，耳机里只听到滋滋声。
- **B36**（2026-12-08）｜有线耳机收录的话可以听懂，但在 Pi 里回听预处理音轨时声音仍然很轻。
- **B37**（2026-12-12）｜在 Windows 上回听录音时，短时间内发生的多个事件可能显示为同一时刻。
- **B42**（2026-12-12）｜Pi 已显示进入 Haru 本地对话时，用户马上说的第一句话可能没有被录入。
- **B46**（2026-12-12）｜录音工具有时会把连续采集的对话标为不完整，导出的音频中还会出现断续的空白。
- **B48**（2026-12-12）｜Haru 在听用户说话时短暂卡顿，即使推理速度已经恢复，后面的回复仍可能一直晚播。
- **B50**（2026-12-13）｜耳机的播放连接中途停止后，Haru 仍可能显示正在通话，却再也听不到声音。
- **B54**（2026-12-14）｜收音队列积满后，用户刚说的几个字可能丢失，停麦时也可能一直等待。

## 二、语音识别（ASR）

- **B05**（2026-12-01）｜启动语音服务时没有自动读取本地已下载好的识别模型，导致没联网时静默退化，识别不出来真话。
- **B11**（2026-12-01）｜说普通话时，识别出来的文字经常变成繁体字。
- **B12**（2026-12-01）｜日常说话经常识别不准，同音字容易写错，中英文夹杂的专业词还会被乱译成不相干的汉字。
- **B44**（2026-12-12）｜普通话短句偶尔会被整句识别成英语或日语。
- **B55**（2026-12-14）｜全 Qwen 试验版刚启动时，前几句有时要等好几秒才能得到回答。

## 三、语音合成（TTS）

- **B06**（2026-12-01）｜没有接入本地极速语音引擎，而拟真语音模型又没限制生成长度，导致要么发出单调蜂鸣声，要么等很久才开口甚至直接卡住。
- **B25**（2026-12-04）｜CosyVoice 3 在本机播报时有时会重复无关的词，或只读出与原句不符的一小段。
- **B40**（2026-12-12）｜正文已经准备好时，用户仍要听完「我来看看这个问题」之类的开场语才能听到答案。
- **B52**（2026-12-14）｜在 8 GB 独显上同时运行两个 Qwen 模型时，说完一句话常要等四秒多才能听到回答。

## 四、回声消除（AEC 与防自激）

- **B07**（2026-12-01）｜电脑外放播报时，助手自己的声音被麦克风收进去后，还没来得及被当作回声过滤掉，就提前触发了打断，甚至把自己的话当成了用户新发的消息。
- **B13**（2026-12-01）｜戴耳机通话本身没有外放回声，但系统在播报时仍然会压低麦克风收音，还容易把识别偏掉的短词误当成助手回声忽略掉。
- **B21**（2026-12-04）｜助手播报与用户说话声音接近时，开启回声过滤会让用户声音变得更难分辨。
- **B26**（2026-12-05）｜数字回声回放中，WebRTC 同时开启降噪和自动增益后，残留回声增多，双讲时的用户声音也偏离原录音更多。
- **B35**（2026-12-08）｜戴耳机听 Pi 播报时，轻声说「停下」有时不会被听见。

## 五、轮次控制与交互状态管理（判停、停播与双模式）

- **B08**（2026-12-01）｜只靠固定停顿时间判断用户有没有说完，说话中途稍微想一下就会被提前截断发出去。
- **B09**（2026-12-01）｜助手边生成边朗读时点击「停播」，只能停掉当前这几句，同一条回复后面新冒出来的文字又会重新开始朗读。
- **B10**（2026-12-01）｜语音输入和实时语音对话混在同一套逻辑里，没办法单纯录一段话填进输入框慢慢改。
- **B14**（2026-12-01）｜助手播报时插话说“停下”，声音只会暂时变小而不会立刻停播，往往要重复说第二遍才能打断，且停下后还会把“停下”当成新问题再回复一遍。
- **B15**（2026-12-01）｜每次说完话后要等较长停顿才确认结束，再加上整段重跑识别、大模型思考和整句语音合成串行等待，整体回应延迟明显偏长。
- **B16**（2026-12-01）｜打开 Pi Desktop 后语音服务不会自动就绪，第一次点击麦克风或语音对话时才开始加载模型。
- **B17**（2026-12-03）｜用户在播报时说「对对对」等附和语，助手会停下播报，并把附和当成新的发言提交。
- **B18**（2026-12-03）｜有人在助手播报时对旁人说话，助手会把这句话当成对自己的指令，停下播报并提交新发言。
- **B19**（2026-12-03）｜启用推测确认时，用户改口否定、调换术语或改报型号，推测控制器仍可能采纳改口前的草稿。
- **B20**（2026-12-03）｜播报时说「先停一下」或「这里先别讲了」，助手会停下并把停播命令当成新问题提交。
- **B22**（2026-12-04）｜助手空闲时，旁人的普通话会被当成用户发言并触发回复。
- **B24**（2026-12-04）｜热机后再次回放同一段技术回复时，评测有时会在后两句尚未播出时结束。
- **B28**（2026-12-07）｜语音延迟表有时会把插话后的新回合标成中断，并漏算中断前已经播出的首音。
- **B29**（2026-12-07）｜语音延迟表有时会漏显示从转写完成到提交请求的耗时。
- **B30**（2026-12-07）｜上一轮还在生成时提交新发言，延迟表可能把上一轮的文字、播报或报错记到新一轮。
- **B31**（2026-12-08）｜打开 Haru 本地对话后，画面明显卡顿，语音很快退出。
- **B33**（2026-12-08）｜在两段播报之间说「停一下」时，助手可能接着念上一轮回答。
- **B34**（2026-12-08）｜录音器连到旧语音后端时，打断页一直没有记录，也没有提示后端需要重启。
- **B38**（2026-12-12）｜桌面工具增加录制操作后，启动自检会把正常显示的录制界面误判为加载失败。
- **B39**（2026-12-12）｜用户在等回答时附和或改口，助手可能继续播报旧答案，并把旧回答的耗时记到新一轮。
- **B41**（2026-12-12）｜用户说「我想问一下」或「把时间改成」后稍作停顿，助手可能提前提交半句话。
- **B45**（2026-12-12）｜用户停顿后已经开始接着说，助手仍可能把后面几个字单独当成一次提问。
- **B43**（2026-12-12）｜Haru 换用较小的 Q6 权重后，仍可能跟不上录音速度并在开麦后不久退出。
- **B47**（2026-12-12）｜开启 Haru 后，即使用户还没说话，助手也可能自顾自地开始播报节目。
- **B49**（2026-12-12）｜用户用普通话提出完整问题时，Haru 有时会提前插话、复述问题或说起无关的节目开场白。
- **B51**（2026-12-13）｜Haru 第一句有回应，之后即使听到用户继续说话，也可能很久不再出声。
- **B53**（2026-12-14）｜Pi 本地双工通话时能听见回答，聊天区却看不到双方说了什么。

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
| **B08** | 2026-12-01 | `inference/server.py` (`ingest_mic_pcm`)、`configs/default.yaml` | 早期固定等待 650 ms，服务端没有使用轮次模型输出的完成度。采用适应性判停后，420 ms 的普通门限仍会截断 470 ms 和 520 ms 的句中停顿。 | 2026-12-08：默认普通句尾等待 600 ms。流式打断已停播后，完整转写至少等待 760 ms，给改口和补充留出时间。 |
| **B09** | 2026-12-01 | `packages/pi-voice/src/voice-session.ts` (`stopSpeaking` / `onMessageUpdate`) | `stopSpeaking()` 清空 `activeGenerationId` 后，同一条回复后续到达的 `text_delta` 会重新触发 `prepareAssistantGeneration()` 继续播报。 | 增加单轮回复静音标志 `speechMutedForReply`，点击「停播」后置为 `true` 跳过本轮后续 delta，直到下一轮 `before_agent_start` 复位。 |
| **B10** | 2026-12-01 | `inference/dictation.py`、`d:\pi\apps\pi-desktop\desktop-voice.ts`、`src/main.tsx` | 原先按键说话与免提对话共用同一 `PiVoiceSessionController`，录音结束直接提交消息并触发播报。 | 拆分为独立听写接口（`/v1/dictation/*`，点按开始/结束将文字写入输入框 `draft`）与实时语音对话模式（`/ws/v1/voice` 全双工通话）。 |
| **B11** | 2026-12-01 | `inference/asr/nemotron_streaming.py` (`_run_hf_whisper_step`)、`packages/interaction/turn-manager.ts` | 本地回退加载的 `openai/whisper-base` 仅传入 `language="zh"`，Whisper 的 `<\|zh\|>` 词表混训了大量港台繁体字幕，未注入简体引导 prompt 也无繁简归一化后处理。 | 切换原生简体中英双语模型（如 Sherpa-ONNX `SenseVoice-Small` / `Paraformer-zh`），或为 Whisper 注入简体引导 prompt 并增加 `opencc` / `zhconv` 繁转简转换。 |
| **B12** | 2026-12-01 | `inference/asr/nemotron_streaming.py`、`inference/server.py`、`inference/audio_io.py` | Whisper 将空闲期整段音频追加到当前句；VAD 假报 300 ms 预卷；原生采样率回退未做抗混叠；同音词和中英混说仍可能被模型误识别。 | 2026-12-01：实时 Whisper 只保留最近 300 ms 预卷，起音时补入一次、连续保留句内音频，partial 每 320 ms 最多推理一次；用跨帧保状态的 FIR 降采样并记录实际采样率。[前后对比](../experiments/2026-12-01-b12-b13-realtime-input.md)；模型精度待离线 A/B。 |
| **B13** | 2026-12-01 | `inference/audio_io.py`、`inference/server.py`、`packages/protocol/index.ts`、`packages/pi-voice/src/voice-session.ts` | 本地守护进程不读 `aec_enabled`；播报时能量门限把弱麦克风信号乘以 `0.08`，文本回声过滤还会丢掉与助手话语重合的真插话。 | 2026-12-01：透传 `aec_enabled`，用 `/voice playback headphones` 同时旁路能量门限与文本过滤；`/voice playback speakers` 保留原外放保护（默认）。见[前后对比](../experiments/2026-12-01-b12-b13-realtime-input.md)。 |
| **B14** | 2026-12-01 | `packages/pi-voice/src/voice-session.ts`、`packages/interaction/turn-manager.ts`、`inference/server.py` | 播报期只在最终转写后确认打断；单字子串「停」可绕过回声过滤，纯停令也会被提交给 LLM。 | 2026-12-01：流式词表与至少 500 ms 的非附和人声触发停播，纯停令在本地处理；真新意图继续提交，保留与前一轮的衔接，外放保持回声过滤。见[回放对比](../experiments/2026-12-01-b14-b15-voice-latency.md)。 |
| **B15** | 2026-12-01 | `inference/server.py`、`inference/asr/nemotron_streaming.py`、`packages/pi-voice/src/voice-session.ts`、`packages/speech/tts-client.ts` | 静音帧复用旧 encoder 输出，重复广播 partial 并在尾音后重做转写；普通发言走保守判停，控制器强制启用较慢的 Qwen3，首句还要额外等 6 个字。 | 2026-12-01：按帧消费新特征、仅发送新 partial，新增有效人声不足 80 ms 时复用转写；本地完整句 420 ms 判停、犹豫保持 1,100 ms，首句从 6 字起可切分且保留后端默认引擎。见[延迟与 Melo 回环质量取舍](../experiments/2026-12-01-b14-b15-voice-latency.md)。 |
| **B16** | 2026-12-01 | `d:\pi\apps\pi-desktop\agent.ts`、`desktop-voice.ts` | 只有听写和语音对话按钮触发模型加载；25 秒等待上限短于本机冷启动实测耗时。 | Pi Desktop 打开初始对话时在后台预热，并将等待上限延长到 60 秒；语音按钮复用进行中的检查，预热不打开麦克风。 |
| **B17** | 2026-12-03 | `packages/interaction/turn-manager.ts`、`packages/pi-voice/src/voice-session.ts` | 附和判断依赖短语和 600 ms 时长上限，常见的重复附和未被覆盖。流式判断先发出取消后，最终转写会走新发言路径。HumDial 普通话回归录音已复现。 | 2026-12-08：识别重复附和和明确让助手继续的整句表达，保留带有新请求的发言。 |
| **B18** | 2026-12-03 | `packages/interaction/turn-manager.ts`、`packages/pi-voice/src/voice-session.ts` | 播报期按识别文本、音频时长及附和词表决定是否打断，缺少说话对象信息。Full-Duplex-Bench 双轮回放的 5 个对旁人说话用例均触发取消及提交。 | 待修。需要判断语音是否面向助手，并与真正的追问配对检查召回率。 |
| **B19** | 2026-12-03 | `packages/interaction/speculative.ts` | 确认逻辑计算无序词集合重叠，词序改变或插入否定词后仍能超过接受阈值。控制器评测的 5 个应废弃样本中误采纳 4 个。 | 待修。发布启用前需验证否定、数字和语义角色变化；当前 Pi 主路径未运行推测生成。 |
| **B20** | 2026-12-03 | `packages/interaction/turn-manager.ts`、`packages/pi-voice/src/voice-session.ts`、`inference/server.py` | 有限词表遗漏了「先停一下」等自然说法，12 会话回放中两套 ASR 均有 5／6 个纯停令在停播后继续提交。停播后 220 ms 的静音阈值还可能将「先停，我查一下日志」拆成两轮。 | 2026-12-08：识别常见停播说法并立即取消旧播报，保留用户续说的时间，再按整句判断是否提交。 |
| **B21** | 2026-12-04 | `inference/audio_io.py` (`_apply_aec_attenuation`) | 回声门控仅按扬声器与麦克风电平判定，把低于门限的混合帧整体乘以 0.08，用户声也随之衰减。15 组固定数字回声的等强度双讲中，近端信号与误差比均下降。 | 待修。比较具备独立播放参考和双讲保护的回声消除方案，在固定数字回放及物理回环上同时验证纯回声和近端人声。 |
| **B22** | 2026-12-04 | `packages/interaction/turn-manager.ts` (`evaluateUserTurn`)、`packages/pi-voice/src/voice-session.ts` | 空闲期提交按人声边界、转写与完成度判定，观察值中没有说话人或讲话对象信息。六条 AISHELL-1 仅背景语音均触发提交。 | 待修。用有明确目标人与旁人的配对语音，验证说话人或讲话对象线索对误提交和正常接话的影响。 |
| **B23** | 2026-12-04 | `evaluation/end_to_end/import_recordings.py` | 导入在验证完所有行之前直接把转换好的 WAV 写入最终目录，后续报错会留下半成品。 | 已修。按输出目录加锁，在同一父目录的临时目录完成全部转换后一次发布，失败后可用原路径重试。 |
| **B24** | 2026-12-04 | `evaluation/end_to_end/pi_replay.ts` | 热机与正式回放的首轮会使用相同的生成编号，软件播放游标仍可能保留热机时的字符进度。旧判据只检查游标空闲和字符进度，Qwen3 正式回放在只播完第 1／3 句时即退出。 | 已修。等到当前回复最后一句的最后一个音频块，再检查同一回复进入空闲状态并确认各句都采集到可听音频。复测时 Melo 和 Qwen3 均播完 3 句。 |
| **B25** | 2026-12-04 | `inference/tts/cosyvoice3_tts.py` (`_extend_qwen_cache_mask`) | CosyVoice 的逐 token 解码仅传入当前步的注意力掩码，Transformers 4.57 将缺失的 KV 缓存位置补为不可见。 | 仅在 CosyVoice 的 Qwen2 实例上补齐已缓存位置的可见掩码。三条技术句的回环 CER 从 185.12% 降至 3.31%。 |
| **B26** | 2026-12-05 | `inference/audio_io.py` (`_WebRtcFrontend`)、`evaluation/interruption/echo_benchmark.py` | 在原 AEC3 输出上同时加入 NS 与 AGC2。15 对数字回放的纯回声 ERLE 配对差中位数下降 5.88 dB，等强度双讲的近端信号与误差比下降 3.09 dB。 | 保留原默认方案。后续分别开关 NS 和 AGC2 定位影响，再用物理回环核对。 |
| **B27** | 2026-12-06 | `evaluation/end_to_end/record_dataset.py` | 启动时没有选中已有录音，回听直接返回；播放使用录音采样率，本机 Realtek WASAPI 拒绝 44.1 kHz。 | 默认选中最新一段，回听按输出设备采样率转换，并在界面显示输出设备或失败原因。 |
| **B28** | 2026-12-07 | `packages/pi-voice/src/voice-session.ts`、`apps/desktop/renderer/latency.ts` | Pi 上一轮的结束事件可能把刚提交的新回合记为取消并清空追踪 ID；分位汇总排除了所有中断回合。 | 等匹配的新请求实际启动后再绑定追踪 ID；各阶段统计截至中断时已取得的观测值。 |
| **B29** | 2026-12-07 | `inference/server.py`、`packages/protocol/index.ts`、`apps/desktop/renderer/latency.ts` | 该列混用 Python 的 `time.time_ns()` 和 Pi 的 `Date.now()`；12 月 7 日的 51 轮导出中，47 次提交有 10 次比最终转写早 1.02–3.43 ms，超过显示逻辑的 1 ms 容差。 | 待修。统一跨进程交接的测量时钟，并用同一份事件记录验证该列的覆盖率和耗时。 |
| **B30** | 2026-12-07 | `packages/pi-voice/src/voice-session.ts` (`submitFinalUserTranscript`、`onMessageUpdate`、`onTurnEnd`) | Pi 正在生成且未触发提前停播时，插件在新发言进入 `steer` 队列时就替换了 `latencyTraceId`。同一会话的两份日志中，第 32、33、39、43、48、51 轮都在 Pi 开始各自回复前记录了可播文本，第 2 轮的服务请求错误被记到第 3 轮。 | 待修。让前一条回复保留自己的追踪 ID，直到 Pi 开始处理已排队的新发言，并核对逐轮文字、音频和错误归属。 |
| **B31** | 2026-12-08 | `d:\pi\apps\pi-desktop\desktop-voice.ts`、`models/haru/` | Pi Desktop 固定加载 Q8_0。该配置在本机 RTX 5070 Laptop GPU 上的单帧耗时中位数约 204 ms，超过 133 ms 的实时预算，音频积压后 speech.cpp 主动结束会话。 | 安装 Q6_K 并优先加载，保留 Q8_0 兼容。同样的三轮录音回放中，单帧耗时中位数降至约 40 ms，超时帧从 519／519 降至 0／519。紧邻复测的整卡显存峰值分别为 7,443 和 7,491 MiB，Q6_K 仍需充足显存，真实麦克风通话与对话质量待验收。 |
| **B32** | 2026-12-08 | `d:\pi\apps\pi-desktop\desktop-voice.ts`、speech.cpp 0.12.0 `tools/cli/microphone.cpp` | 同一 Realtek 麦克风经 PortAudio 可取得非零信号，Haru 自带采集在约 4 秒的探测中复现连续 3 秒全零，改为设备原生声道也可复现。另用已知问句离线回放，Q6_K 的生成音频可转写，但内容答非所问。耳机噪声的来源仍待确认。 | 待修。先用同一设备比较 Haru 采集和 VoiceAgent 已有音频链路，再做设备回环和多轮中文对话验收。单独缩短会话上限可省显存，不能作为收音或对话质量修复。 |
| **B33** | 2026-12-08 | `packages/pi-voice/src/voice-session.ts` | 播放游标在分段合成间隙可回到空闲，控制器因此跳过停播判断。同一回复后续语音仍可能开始播放。 | 按仍待播放的回复识别停令，取消对应生成、清掉待播音频，屏蔽该回复后续到达的文本和旧播放游标。 |
| **B34** | 2026-12-08 | `inference/server.py`、`apps/desktop/renderer/main.tsx` | 前一天启动的后端仍报告兼容的延迟记录版本，界面误以为它也能上报打断事件。 | 健康接口单独报告打断记录版本。界面发现版本缺失时提示重启语音后端。 |
| **B35** | 2026-12-08 | `packages/pi-voice/src/voice-session.ts`、`inference/server.py`、`inference/audio_io.py` | Pi Desktop 没有显式播放模式时仍发送外放档，导致耳机也走 WebRTC 外放回声消除。无回声的轻声停令回放中，最弱一档的 VAD 只检出 3／6 条。 | 未指定模式时按所选输出设备或系统默认设备判断。耳机处理后，最弱一档检出 6／6 条，X-ASR 与 Melo 的软件回放停播通过数从 1／6 增至 5／6。同样通过的 5 条切到 ASR Partial 后，软件停声 P95 从 2,626 ms 降至 1,860 ms。实际设备的漏音和停播延迟待实测。 |
| **B36** | 2026-12-08 | `inference/audio_io.py` | 同一句话的耳机输入峰值比内置阵列低约 18.5 dB，硬件侧原因尚未确定，原有耳机自动增益上限为 6 dB。 | 耳机模式的 WebRTC 自动增益上限提高到 24 dB。五段真实弱声回放的 RMS 中位数从 −48.6 升至 −36.0 dBFS；同样五段单字「停」的 X-ASR 转写仍为空。 |
| **B37** | 2026-12-12 | `inference/audio_io.py`、`inference/interruption_recording.py` | 本机 Windows Python 3.11 的 `time.monotonic()` 使用 GetTickCount64，报告分辨率为 15.625 ms，无法稳定区分相邻的毫秒级事件。 | 音轨、事件和录制时长统一使用 `time.perf_counter()`，用固定偏移对齐纪元时间，Pi 经五次往返校准。 |
| **B38** | 2026-12-12 | `apps/desktop/electron-main.cjs` | 旧自检要求页面全部按钮文字拼接后恰好为「开始记录/导出日志」，新增模式、标记和历史操作后无法匹配。 | 检查录制区的主按钮和模式选择器，在轻量模式下验证真实连接和启停，避免自检创建录音。 |
| **B39** | 2026-12-12 | `packages/pi-voice/src/voice-session.ts`、`packages/pi-voice/src/index.ts` | 未出声时普通改口走排队路径，提交时就切换计时归属，且 Pi 的取消操作可能异步完成。 | 在语音请求等待首文本期间识别明确改口，等取消完成再发新请求。普通追加消息在 Pi 真正接收时切换回合。 |
| **B40** | 2026-12-12 | `packages/speech/tts-client.ts`、`packages/pi-voice/src/voice-session.ts` | 独立等待语先占用合成和播放队列。 | Pi 分句时先保留可省略的等待语，出现正文才跳过，单独成句的回复在结束时正常播出。 |
| **B41** | 2026-12-12 | `inference/server.py`、`packages/interaction/turn-manager.ts` | 未完句规则没有识别常见提问开头和缺少宾语的改口。 | 对这些表达使用现有保守超时，后续转写补全后恢复正常判停。 |
| **B42** | 2026-12-12 | `D:/pi/apps/pi-desktop/desktop-voice.ts`、`inference/haru_live.py`、speech.cpp 0.12.0 `tools/cli/talk.cpp` | Pi 创建子进程后立即显示对话中。手选设备时 Python 在模型加载和会话初始化后才开麦，本机两次回放这两步合计约 20.2 和 15.2 秒。双默认设备走原生程序，初始化结束时会清掉先前的录音。 | 默认及指定设备统一经 Python 调用 WASAPI，预检通过并收到首帧后再提示可以说话，显示电平和连续全零提醒。Pi 模拟子进程测试中提前显示就绪从 4／4 降到 0／4。 |
| **B43** | 2026-12-12 | `D:/pi/apps/pi-desktop/desktop-voice.ts`、`inference/haru_live.py`、`outputs/haru-diagnosis-20261212/` | 本机 Q6_K 两次离线回放分别有 284／284 和 136／136 帧超过 133 ms。按实测耗时模拟每 20 ms 录入一帧，六段均在 1.44～1.86 秒触发队列溢出。两次都观察到约 2 GiB 共享 GPU 内存，降速的具体原因尚未隔离。 | Haru 默认使用 256 MiB Vulkan 分块，显存严重不足时在加载前提示，开麦前用独立会话实测连续帧速度。同样六段慢速记录均在开麦前被拦截。预检不能保证中途负载不变，保留积压保护。 |
| **B44** | 2026-12-12 | `inference/asr/nemotron_streaming.py`、`inference/runtime_manager.py` | SenseVoice 自动识别语种时会将部分中文短音频判成外语，直接指定中文又会损害混说技术词。 | 中文模式下保留自动识别，对没有汉字的外文转写用中文再识别一次，得到汉字才替换。显式设置 `VOICE_AGENT_SENSEVOICE_LANGUAGE` 时只运行指定模式。 |
| **B45** | 2026-12-12 | `inference/server.py`、`packages/interaction/turn-manager.ts`、`configs/default.yaml` | 静音末尾重新出现的弱人声未过语音阈值，离恢复说话仅约 40 ms 就提交，且部分未完中文从句被当作完整句。 | Hybrid 对弱人声再观察 200 ms，普通句最长等到 1100 ms，中文未完句默认等到 1500 ms。回放中原先独立的日文片段并入前句并识别为“也可以”。 |
| **B46** | 2026-12-12 | `inference/interruption_recording.py` | 录音中 20 ms 的输入帧成对到达，回调间隔交替接近 40 ms 和 0 ms，按回调时间拼接 WAV 会反复补零、裁切。 | 待修。按采样位置重建连续音频并单独核对设备丢帧。本次复测使用按帧保存的 processed.pcm 和原始 VAD 记录。 |
| **B47** | 2026-12-12 | `inference/haru_live.py`、`outputs/haru-opt-20261212/` | 录音启动后立即把静音送进模型并播放返回音频，Q6_K 在全零输入的第 1.26 秒就出现节目开场白。 | 仅在第一句前检测人声，保留最近 400 ms 音频，检测到后连续传入双向对话。五分钟静音模拟中正式对话推理步数从 2,249 降至 0。 |
| **B48** | 2026-12-12 | `inference/haru_live.py`、`outputs/haru-dialogue-20261212/latency.py` | 模型追赶积压的录音时会集中返回多帧静音，播放器逐帧排队，恢复实时速度后仍有额外等待。 | 连续静音只填到 400 ms，若说话时播放队列已耗尽则保留恢复后的缓冲。模拟单帧耗时 510 ms，六题尾音到测试音的中位数从 1003 ms 降至 790 ms，正常速度下持平。 |
| **B49** | 2026-12-12 | `inference/haru_live.py`、`outputs/haru-dialogue-20261212/study.py` | 直送六个独立首问，Q6_K 在 CPU 离线生成的文本和声音中仍能复现，排除了缺少追问前文和实际声卡的影响，模型内部原因尚未定位。 | 待修。开口偏置调至 −0.7 后提前超过 200 ms 发声从 3／6 降到 1／6，发声中位时刻却推迟 730 ms，观察窗内可用回答仍为 0／6。未替换默认参数，待在相同 GPU 条件下复核。 |
| **B50** | 2026-12-13 | `inference/audio_io.py`、`inference/haru_live.py`、`outputs/haru-fix-20261213/check.py` | 同一输出设备复用旧流时没有检查流是否仍在工作，队列停止消耗也不报错。仅在模拟故障中复现。 | 停止或关闭的输出流在下次入队时重开，两个故障用例恢复播放从 0／2 到 2／2。无法重开或播放进度持续停滞时提示设备问题。 |
| **B51** | 2026-12-13 | `inference/haru_live.py`、`D:/pi/apps/pi-desktop/desktop-voice.ts`、`outputs/haru-fix-20261213/` | 真机收音正常，模型侧输出长时间接近静音。固定 Q6、同一批问题和两组种子，连续对话时 3／12 次在尾音后四秒内累计出声至少 300 ms，每题重开为 12／12。多轮生成状态影响出声，内部原因尚未隔离。 | 缓解。显示实际设备和收音、模型输出、播放进度，疑似漏答时提供手动重开，沿用已加载权重。继续等待保留前文。出声不保证答对，连续漏答仍待解决。 |
| **B52** | 2026-12-14 | `packages/pi-voice/src/local.ts`、`inference/server.py`、`inference/tts/qwen3_trt_tts.py`、`outputs/dual-qwen-1214/` | 新组合试跑时，对话模型全量上卡，合成模型也加载重复的解码权重和整张词表，整卡占用约 7.7 GB，定稿后才开始生成。仅减少对话模型上卡层数，五条回放首音中位数从 4268 ms 降至 1752 ms。 | 按可用显存分配对话模型，合成模型只将查到的词向量传入显卡，复用首段预合成并缩短首段静音。首轮扩展回放中位数为 908 ms，仍有 4／13 条超过一秒。 |
| **B53** | 2026-12-14 | `packages/pi-voice/src/voice-session.ts`、`packages/pi-voice/src/local.ts`、`D:/pi/apps/pi-desktop/desktop-voice.ts`、`D:/pi/apps/pi-desktop/src/local-transcript.tsx` | 本地问答不经过 Pi Agent，桌面只接收语音状态，未收到控制器已记录的对话。 | 在提问定稿、回答分段和打断时按轮次更新界面。两种引擎的模拟回放合计从 0／4 轮可见提升到 4／4，未显示预生成草稿。 |
| **B54** | 2026-12-14 | `inference/server.py`、`tests/test_qwen_duplex.py` | 收音队列容量为 64 帧。溢出时把含排队时间的四元组拆成三个值，导致回调抛错且未更新完成计数。 | 按四个字段取出最旧帧并标记完成。连续推入 71 帧的无设备测试中，最新一帧到达检测器由 0/1 变为 1/1。 |
| **B55** | 2026-12-14 | `inference/asr/qwen_gguf.py`、`outputs/qwen-duplex-1214/` | 首次处理不同长度的音频时，Vulkan 识别耗时出现尖峰。只做默认预热时，24 条整句解码 P50 58.7 ms、P95 2799.5 ms。 | 就绪前用不同长度的合成静音预热，代价为启动变慢。13 条联合回放中尾音到定稿 P95 从 1530.5 ms 降至 655.1 ms，同轮也调整了对话和合成配置。长语音仍需验证。 |
