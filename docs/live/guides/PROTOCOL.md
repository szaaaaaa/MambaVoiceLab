# Pi 语音会话协议与代码入口

本页覆盖 Pi Agent 和本地级联双工使用的语音服务。事件字段由 [TypeScript 协议](../../../packages/protocol/index.ts)定义，二进制封包见 [Python 编解码器](../../../inference/protocol.py)，实际路由和事件处理见 [FastAPI 服务](../../../inference/server.py)。早期[设计草案](../../archive/v2/PROTOCOL.md)保留在归档中。

## 连接与设备

- 按 [README](../../../README.md#windows-快速开始)手动启动时，默认示例为 `127.0.0.1:8765`。Pi Desktop 的[本地双工启动器](../../../packages/pi-voice/src/local.ts)为语音和对话服务分别分配本机端口，在通话结束时停止自己启动的进程。检查状态时要使用该会话的实际端口。
- `/ws/v1/voice` 处理语音事件。发送 `session.init` 时声明 `sample_rate`、`role`、`audio_mode`，并按需指定设备、播放模式、识别与合成引擎。控制端使用 `controller`，旁路观测端使用 `observer`。本地设备模式由当前控制端占用，同一设备避免重复打开。
- `local_device` 由 [Python 音频服务](../../../inference/audio_io.py)打开麦克风和播放设备。`ws_pcm` 由客户端收发 PCM。Haru 使用独立的[本地进程](../../../inference/haru_live.py)，其他实验路径见 [E02 输入对照](../research/E01_E02.md)。

## 从收音到播放

| 阶段 | 事件与应用边界 |
| --- | --- |
| 采集 | `audio.control` 控制麦克风或按键说话。`audio.level` 和 `vad.start/state/end` 反映电平与人声边界。 |
| 转写 | `asr.partial` 可更新显示或触发提前计算。`asr.preview` 用 `preview_id` 标识候选，`asr.final` 给出最终转写。用户恢复讲话时旧预览可能失效。 |
| 首段准备 | 本地设备会话可用 `prepare_first_clause` 开启预合成。`tts.prepare` 携带预览 ID 和首段文字。[本地对话控制器](../../../packages/pi-voice/src/local-dialogue.ts)负责验证草稿、定稿和历史，预合成不会自行触发播放。 |
| 合成与进度 | `tts.synthesize` 携带段序号、文字范围、音色和代次标签。`tts.chunk` 标注采样率、时长和分块进度。`playback.cursor` 报告已播位置，客户端可通过 `playback.ack` 确认播放。 |
| 打断与取消 | `generation.cancel` 指定目标代次、数值标签、原因和已听位置。[会话控制器](../../../packages/pi-voice/src/voice-session.ts)与[交互状态](../../../packages/interaction/)共同维护中断后的历史。到达播放队列与用户实际听到之间仍有设备延迟。 |

JSON 信封使用 `v`、`type`、`event_id`、`timestamp_ms`、`session_id` 和 `payload`，轮次与生成事件按需附上 `turn_id` 和 `generation_id`。二进制帧使用数值 `generation_tag` 关联播放代次。编码器默认写版本 1，二进制解码兼容 1、2。

PCM 头部共 24 字节，小端序 `<HBBIdII`。依次为魔数 `0x5641`、版本、流类型、序号、毫秒时间戳、采样率、代次标签。流类型 1 为麦克风，2 为合成音频，3 为回声参考。负载为 16 位有符号 PCM。

## 诊断与控制

| 路径 | 用途 |
| --- | --- |
| `GET /health`、`GET /models`、`GET /v1/devices` | 核对当前服务、已加载模型与可用音频设备 |
| `POST /v1/dictation/{start,stop,cancel,transcribe}` | 独立听写和短音频转写 |
| `GET /v1/models/registry`、`POST /v1/models/activate` | 查询和切换注册的组件 |
| `POST /v1/ab-test/{asr,tts}`、`GET /v1/experiments` | 组件试验和实验记录 |
| `/ws/v1/latency` | 订阅延迟标记。完整诊断和实听时延的测量方法见[评测手册](../VoiceAgent_Benchmark_v2.md)。 |
