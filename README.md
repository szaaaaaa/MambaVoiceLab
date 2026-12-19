# MambaVoiceLab

MambaVoiceLab 为 Pi 提供**本地双工对话、语音任务会话和回归评测**。日常聊天可以在笔记本上完成识别、回答和播报。需要操作工具时，将发言交给 Pi Agent。项目也保留独立听写、原生语音模型对照和桌面诊断。

[Mamba Voice 产品计划](docs/live/product/PRODUCT_PLAN.md) · [研究实验计划](docs/live/research/EXPERIMENT_PLAN.md) · [架构演变与目标](docs/live/VoiceAgent_PRD.md) · [E02 输入对照](docs/live/research/E01_E02.md) · [Qwen4 延迟实验](docs/live/engineering/QWEN4_E06_E08.md) · [E09 轮次与增量合成](docs/live/engineering/QWEN4_E09.md) · [Windows 快速开始](#windows-快速开始) · [Benchmark v2.1](#benchmark-v21) · [文档索引](docs/README.md)

## 在 Windows 上试用语音操控

双击桌面或开始菜单的 **Mamba Voice**。点击输入框左侧的麦克风，说“打开浏览器”。转写在输入框里更新，语音定稿后直接执行。也可以打字后按 Enter。每次只执行一个支持的动作。模型规划的动作、点击和记事本输入也不需要再次确认。

说“打开计算器”，等计算器出现在前台后说“关闭计算器”。关闭口令只针对当前计算器窗口，助手不会查找并关闭后台窗口。打开指定应用无需读屏。实时收音没有得到文字或只识别到语气词时，看板记为未执行，助手继续监听。

点击 **…** 展开小看板，再点一次收起。记录仅在本次运行的内存中保留，退出后清空。

- **操作记录**保留最近 50 条，按时间显示转写、实际发送的动作和耗时。尝试执行不计作已发送。发送键鼠输入只说明 Windows 已接收，任务是否完成需看应用结果。
- **日志**保留最新 100 条事件，错误到来时省略号出现红点。打开日志后清除未读标记。
- **计时**从主进程收到最终音频或文字开始。响应延迟截至调用执行器。执行耗时包含系统回读，二者之和为总计。视觉首字已计入规划。没有测量的阶段不显示。录音、停顿判定和音频提交前的时间不计入总计。

急停按 **Ctrl + Alt + Space**，在助手里也可以按 Esc。急停关闭麦克风并取消后续操作，已发出的动作无法撤回。说“取消”保留监听，改口、切窗和手动编辑会取消旧任务。

助手从开口起核对目标窗口。说话期间同一窗口内的鼠标移动不会撤销下一条指令。提交最终音频或文字后，新的键鼠输入或焦点变化可能取消操作。执行点击前还会复核目标区域。

模型就绪即开始看屏，范围为目标窗口所在的整块显示器。右键 **…** 可以暂停或恢复看屏、退出。显示器上其他窗口也可能可见，处理隐私内容时请暂停。窗口内 Ctrl + O 可导入 10 秒以内的 WAV。导入的指令也会直接执行，请只选择自己准备的指令录音。

在准备好模型和依赖的 Windows 工作区，首次安装或更新应用时先关掉窗口，再从仓库根目录执行 `npm run computer-use:install`。程序在 `release/Mamba Voice/Mamba Voice.exe`，图标指向该文件。保留整个程序目录和工作区内的模型、`.venv`、`inference`。开发时可用 `npm run computer-use` 直接启动源码。

本地 [Qwen3-ASR、Qwen4 双分片及视觉投影](models/README.md)常驻，不加载 TTS。识别每约 800 ms 重算累计音频，安静约 480 ms 后定稿。Qwen4 流式输出视觉规划与读屏回答。已知固定口令不依赖读屏。详见 [CU10 实测与限制](docs/live/product/CU10_WINDOWS.md)。开发验证时先退出助手。`npm run computer-use:check-desktop` 读取真实屏幕并使用合成语音，禁用动作执行。`npm run computer-use:check-ui` 用模拟事件检查小看板，不访问真实桌面。`npm run computer-use:smoke` 只跑 [CU09 内嵌算子图回归](docs/live/research/CU09_MVP.md)。

## 在 Pi 中选择对话方式

| 需要 | 入口与能力 |
| --- | --- |
| 本机聊天，显示双方对话 | 配套 Windows Pi Desktop 的「设置 → 语音设置 → 语音组件 → 实时语音对话 → 本地双工」。标准架构用 SenseVoice 和 Qwen3 4B。全 Qwen、Ling、Qwen4 选项使用 Qwen3-ASR 和 Qwen3-TTS。选 MoE 时使用自动分配。详见[本地模型](models/README.md)和[实测记录](docs/live/engineering/PI_ALL_QWEN_DUPLEX.md)。 |
| 让 Pi 处理任务 | 使用 Pi Agent 语音会话。下方快速开始演示命令行扩展。语言模型和工具由宿主配置，使用在线服务时对话内容可能发往远端。 |
| 对比实验模型 | Haru-4B 按帧同时听说。要试新架构，先结束通话，选「本地双工」，将「本地推理」调成「自动分配」，再从「本地双工架构」选择 「E02 · 文字对照 0.8B + MeloTTS」或「E02 · Rush 0.8B + MeloTTS」。先核对[实验记录中的模型准备和可用范围](docs/live/research/E01_E02.md)。 |

**[两个研究方向](docs/live/research/EXPERIMENT_PLAN.md)** 分别探索自然语音对话和全本地电脑操作。[E12 三模型表征对齐](docs/live/research/E12_ALIGNMENT.md)和 [E13 多人同句复核](docs/live/research/E13_LAYERS.md#b-真人同句结果)已完成离线内容检索，尚未验证合成效果。[E11](docs/live/research/E11_PROSODY.md) 研究相同文字下的语气差别，[CU01](docs/live/research/CU01_PLANNING.md) 研究关闭 TTS 后的操作规划。当前本地双工仍只对话。复现与记录见[实验规范](docs/live/research/EXPERIMENT_PROTOCOL.md)。

**本机部署目标**是在 8 GB 显卡上保留回答质量，让软件首音 P50 ≤700 ms、P95 ≤1 秒，主动打断停声 P95 ≤200 ms，新增显存 ≤5 GiB、进程树工作集 ≤10 GiB。Qwen4-35B-A3B 在[上一轮调优](docs/live/engineering/PI_ALL_QWEN_DUPLEX.md)的 13 条合成回放中，软件首音 P50 / P95 为 1,119 / 1,318 ms。接入实验选项后重跑同组样本为 1,185 / 1,726.4 ms，新增整卡显存峰值 5,307 MiB，工作集峰值 12,562 MiB。真实耳机延迟和长对话仍需单独验证。

## 语音链路

```mermaid
flowchart LR
    Mic["麦克风"] --> Input["PCM 采集与预卷"]
    Input --> VAD["VAD 人声检测"]
    VAD --> ASR["ASR 中间与最终转写"]
    VAD --> Turn["判停、停顿与打断"]
    ASR --> Turn
    Turn -->|"任务会话"| Pi["Pi Agent"]
    ASR -->|"本地双工可提前拟答"| Local["本地对话模型"]
    Local -->|"候选回答"| Check["定稿与历史核对"]
    Turn -->|"确认发言"| Check
    Check --> Sentence["朗读文本分句"]
    Pi -->|"流式文本"| Sentence
    Sentence --> TTS["本地 TTS"]
    TTS --> Queue["播放队列与游标"]
    Queue --> Speaker["耳机或扬声器"]
    Queue -->|"播放进度"| Turn
    Turn -->|"取消当前代次"| Queue
    Input --> Haru["Haru 按帧同时听说"] --> Queue
    VAD --> SV["SenseVoice · CPU"] --> Text["E02 · Qwen3.5-0.8B 文字对照"] --> Melo
    VAD -->|"单轮音频"| E02["E02 · Rush"] --> Melo["MeloTTS · CPU"] --> Queue
```

**实验状态（2026-12-14）**　E02 两种输入共用 Qwen3.5-0.8B 基座和 CPU 上的 MeloTTS。文字对照把 SenseVoice 字幕交给语言模型，Rush 将语音特征直接送入模型，字幕仅供参考。每轮独立作答，播报中可打断。下表说明原有级联路径，实验模式见[复现记录](docs/live/research/E01_E02.md)。

| 阶段 | 实现与边界 |
| --- | --- |
| **收音与起音** | [Python 音频守护进程](inference/audio_io.py)通过 PortAudio 访问本机设备。默认输入是 16 kHz 单声道 PCM，以 20 ms 为帧，并保留 300 ms 预卷，避免 VAD 确认起音时丢掉句首。 |
| **识别与判停** | Silero VAD 提供人声边界，ASR 产生 partial 和 final。默认 Hybrid 结合静音时长和转写完成度决定何时结束收音，对普通发言与疑似句中停顿使用不同的等待时长。CausalTurnGRU 输出完成、抢话和附和概率，供轮次策略和遥测使用。 |
| **接话与播报** | [Pi 扩展](packages/pi-voice)通过 `/ws/v1/voice` 接收语音事件。[本地双工](packages/pi-voice/src/local-dialogue.ts)可提前拟答、分句并预合成首段，定稿核对后才播放。任务会话则播报 Pi 宿主的流式回复。 |
| **打断与附和** | [互动状态机](packages/interaction)结合转写、轮次预测和播放状态判断是否停止播报。纯停止指令可在本地处理，附和可继续播报。确认打断后取消旧代次，并根据播放游标区分已播和未播的内容。 |

Pi 通常使用 `local_device`，由 Python 后端接管收音和播报。客户端也可以使用 `ws_pcm` 直接传输音频帧。`observer` 角色可订阅遥测。独立听写通过 `/v1/dictation/*` 返回转写文本，供宿主填入输入框。协议和服务入口见 [实时通信协议](docs/live/guides/PROTOCOL.md)与 [FastAPI 实现](inference/server.py)。

## Windows 快速开始

### 准备环境和模型

准备 Git、Python 3.11、Node.js 22 或更新版本和音频设备。以下步骤针对 Pi CLI 任务会话，需安装 Pi CLI 并配置语言模型，见 [Pi 快速入门](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/quickstart.md)。本仓库的 `npm run desktop` 启动语音诊断工作台。配套 Pi Desktop 在独立工作区维护，本地双工由它按需启动服务。

下面以 **Whisper base + CPU MeloTTS** 启动。已有仓库时，从创建虚拟环境开始执行。模型下载完成后，语音服务从本地 `models/` 读取权重。

```powershell
git clone --branch development https://github.com/szaaaaaa/MambaVoiceLab.git
Set-Location MambaVoiceLab
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[inference,eval]" onnxruntime sherpa-onnx
npm ci
& $py -m scripts.download_asr_model --repo-id openai/whisper-base
& .\.venv\Scripts\hf.exe download csukuangfj/vits-melo-tts-zh_en --local-dir models/tts/onnx/vits-melo-tts-zh_en
```

MeloTTS 目录应包含 `model.onnx`、`tokens.txt` 和 `lexicon.txt`。CausalTurnGRU 默认检查点路径是 `models/turn_adapter/causal_gru_best.pt`，Git 仓库不附带训练权重。比较判停策略前，先准备对应的权重，并在 `/health` 核对适配器版本。GPU 环境、模型目录和训练方式见[模型说明](models/README.md)和[开发与实验指南](docs/live/guides/DEVELOPMENT_AND_EXPERIMENTS.md)。

### 启动后端并连接 Pi

在仓库根目录的第一个终端启动本地服务并保持运行。

```powershell
$env:VOICE_AGENT_LOAD_HEAVY_MODELS = "1"
$env:VOICE_AGENT_ASR_ENGINE = "whisper_base"
$env:VOICE_AGENT_DEFAULT_TTS_ENGINE = "melo"
& .\.venv\Scripts\python.exe -m uvicorn inference.server:app --host 127.0.0.1 --port 8765
```

在第二个终端检查实际加载的语音模型与设备，再安装并启用 Pi 扩展。

```powershell
(Invoke-RestMethod http://127.0.0.1:8765/health).models | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8765/v1/devices
pi install (Resolve-Path .\packages\pi-voice).Path
pi --voice
```

| Pi 命令 | 用途 |
| --- | --- |
| `/voice status` | 检查连接、语音模式、TTS 和播放配置 |
| `/voice on` 或 `/voice handsfree` | 开启免提全双工语音 |
| `/voice ptt` | 进入按键说话，按 `Alt+V` 开始或结束本次发言 |
| `/voice playback headphones` 或 `/voice playback speakers` | 选择耳机或外放。外放保留麦克风回声保护，耳机模式旁路外放衰减和文本回声过滤 |
| `/voice asr <引擎>` | 切换 `whisper_base`、`whisper_turbo`、`sensevoice` 或 `qwen3_asr` |
| `/voice engine melo` 或 `/voice engine qwen3` | 切换已准备的 TTS 引擎 |
| `/voice off` | 关闭语音模式 |

第一次使用时，先说一句短指令，确认文本被 Pi 接收并完成播报，再在播报中说「停下」检查打断。切换模型后用 `/health` 确认实际加载的后端。

语音请求还在等待首段文本时，说「不对，改成周二」等明确的更正可以取消旧请求并重新提交。普通追问仍按 Pi 的顺序处理。说到「我想问一下」或「改成」后停顿时，默认等待上限从 600 ms 延长到 1100 ms，补全后恢复普通判停。若回复以独立的「我来看看这个问题。」等等待语开头，语音会优先播报后续正文，Pi 中的原文保留。评估时分别比较首次出声和正文首音。

## Benchmark v2.1

Benchmark 围绕两个问题组织。组件 A/B 看模型是否改善准确率、速度或音质，系统 A/B 看收益经过收音、判停和播报后是否仍然成立。对比时固定语料、设备和无关配置，只切换被测因素。每次运行使用新的输出目录，保留逐样本结果、运行配置和 `comparison.json`。

| 评测范围 | 主要指标 |
| --- | --- |
| **ASR** | 中文 CER、英文 WER、中英混合错误率 MER、技术词召回与误报、整句解码 P95、实时率 RTF |
| **TTS** | 首个音频块延迟、RTF、回环转写错误率。音质和自然度另做真人盲听 |
| **轮次与交互** | EOT F1 和 Recall、判停延迟、句中误截断、打断成功率、误打断与附和误停播 |
| **端到端与资源** | 尾音到软件首音或内容首音的 P50/P95、用户起音到软件停声、回复覆盖率、峰值显存 |

### 复跑同条件对照

以下命令在仓库根目录执行。先下载 Whisper Turbo，默认的系统回放使用已准备的 MeloTTS。系统回放自行启动后端和 Pi 控制器，用固定文本生成回复，便于对照语音链路。可加 `--limit 3` 先冒烟，完整默认集有 15 条合成用例。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.download_asr_model --repo-id openai/whisper-large-v3-turbo
& $py -m evaluation.runner --mode system --suite core --baseline whisper_base:melo --candidate whisper_turbo:melo --out data/eval_sets/system/runs/benchmark-system-ab
```

组件 ASR 对照使用 ASCEND 混说回归集。按 [Benchmark 实施手册](docs/live/VoiceAgent_Benchmark_v2.md#131-开发版入口)下载固定版本的验证分片，保存为 `data/raw/ascend/validation-00000-of-00001.parquet`，再生成语料清单。

```powershell
& $py -m pip install pyarrow
& $py -m evaluation.asr.build_ascend_corpus --parquet data/raw/ascend/validation-00000-of-00001.parquet --out data/eval_sets/asr/ascend-zh-mixed-v1
```

如需测试 SenseVoice 或 Qwen3-ASR，可用 `& $py -m scripts.download_asr_model --all-compare` 下载权重，Qwen3-ASR 另需 `qwen-asr`。

TTS 示例使用 Whisper Turbo 做回环转写。先配置兼容的 CUDA 版 PyTorch，再准备 Qwen3-TTS。

```powershell
& $py -m pip install qwen-tts
& .\.venv\Scripts\hf.exe download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --cache-dir models/hf_cache/hub
```

```powershell
& $py -m evaluation.runner --mode component --suite asr --baseline whisper_base --candidate whisper_turbo --corpus data/eval_sets/asr/ascend-zh-mixed-v1 --out outputs/benchmark-asr-ab
& $py -m evaluation.runner --mode component --suite tts --baseline melo --candidate qwen3 --out data/eval_sets/tts/runs/benchmark-tts-ab
```

评估代码改动时，分别在改前和改后的代码上用同一模型配置生成系统 `report.json`，然后配对比较。

```powershell
& $py -m evaluation.runner --mode compare --suite core --baseline outputs/before/report.json --candidate outputs/after/report.json --out outputs/benchmark-code-ab
```

### 如何判断结果

- **先看行为和覆盖率。** 一起检查通过数、缺失回复、误截断和误停播，再看共同通过用例的首音和停声分布。
- **分开报告软件和设备延迟。** 默认工程回归用能量代理尾点与软件播放队列。正式验收使用独立留出的语音和预先冻结的门槛，人工复核语音尾点，并用设备回环测量实际首音和停声。
- **保留取舍。** 已归档的 430 段 ASR 对照中，Qwen3-ASR 的 WenetSpeech CER 为 **4.79%**，SenseVoice 为 **7.60%**。同一报告的整句 P95 则分别是 **927 ms** 和 **218 ms**。实时接话延迟另用系统回放验证。[公开语料报告](docs/experiments/2026-12-02-public-asr-benchmark.md)

[Benchmark v2.1 手册](docs/live/VoiceAgent_Benchmark_v2.md)收录了语料构建、回放标注、配对区间、留出验收和真机回环。实时输入与耳机模式的模块回归可参照 [B12/B13 评测报告](docs/experiments/2026-12-01-b12-b13-realtime-input.md)。

本地录音、语料、标注、特征和评测清单统一分类存入 [`data/`](data/README.md)。双击 [录音工具](scripts/record-dataset.cmd) 即可采集个人 ASR 语料，默认写入 `data/recordings/personal-asr/`。窗口内的操作见 [个人语料采集](docs/live/VoiceAgent_Benchmark_v2.md#个人语料采集)。

## 开发入口

| 目录 | 用途 |
| --- | --- |
| [inference/](inference) | FastAPI、音频 I/O、ASR、TTS、听写和轮次预测 |
| [packages/pi-voice/](packages/pi-voice) · [packages/interaction/](packages/interaction) | Pi 扩展、轮次状态机、打断和播放游标 |
| [packages/protocol/](packages/protocol) · [packages/speech/](packages/speech) | WebSocket 协议、语音客户端和播报分句 |
| [evaluation/](evaluation) · [training/](training) | 评测脚本、语料处理、训练与检查点注册 |
| [configs/default.yaml](configs/default.yaml) · [AGENTS.md](AGENTS.md) | 默认运行参数、模块评测入口和提交前验证要求 |

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[inference,dev,eval]"
& $py -m pytest -q
npm test
npm run typecheck
```

用 `npm run desktop` 打开「语音会话诊断」。默认使用「完整诊断」。在 Pi 语音会话中说话前点「开始记录」，遇到问题点「标记问题」，回答播完后点「停止记录」。一次录制即可查看延迟、判停和打断。录制时实时预览只显示订阅后收到的回合，停止后从本机读取完整会话。

只需计时时，开始前选「轻量计时」。该模式不录音、不保存转写，记录仅保留在当前窗口，关闭前请导出 JSONL。时间点和模型标识会写入日志。语音尾点和设备首音均为估算。

要定位内容首音瓶颈，请使用新版 Python 后端与 Pi 插件，查看「内容首音瓶颈」中的前三个阶段。切换普通轮或工具轮可以同时更新延迟概览和瓶颈排行。「最慢 5%」只筛选瓶颈排行，点击「全部阶段」查看完整排名。选中回合后点击「耗时明细」查看瀑布图和模型请求。右上角「导出」可保存当前会话、CSV、分析 JSON 或 HTML。耗时占比取所选完整回合的阶段总耗时除以这些回合的内容首音总耗时。取消、忽略、失败、关键时间点缺失或倒序的回合不进排行。请求前回调到首个文本增量包含主机、网络与服务端等待。响应头可能缺失，工具轮或多次请求的等待合并显示，每次调用的原始时间仍可查看。

完整诊断会保存三轨音频、转写、逐帧预测、判停依据和延迟事件。在回合列表或「逐轮耗时表」中选择回合，播放器和时间线会定位到该轮估算尾音。ASR、模型、合成、设备输出和打断事件共用同一时间轴。展开「帧数据与事件定位」可选择未触发判停的静音区段，结合波形、人声概率、完成概率、静音与阈值曲线回听。播放器与光标同步。展开「判停复核」，用「取光标」填写发声起点、真实尾音和观察结束时间。每次标注一个不重叠的窗口，句中停顿的右边界取恢复说话的时刻，正常结束的右边界取下一次发言前或本次录音结束。漏检也可手工标注。完整 ZIP 含敏感录音和转写，人工标注保存在 `turn-labels.json`。出现丢帧、缺轨、时间缺失时请核对录音完整性。

判停评估限定于人工复核窗口，按左闭右开计算。正常结束与主动打断期望尾音后出现一次判停，过早或多余的判停记误报。句中停顿和犹豫合计作为误截断率的分母，提前提交和提前出声分别计数。人工尾音用于复核结果，自动瓶颈排行仍使用 VAD 估算尾音。旧版[时序图](docs/archive/v2/voice-cascade-timeline-v2.svg)和[执行图](docs/archive/v2/voice-cascade-execution-v2.svg)只作早期级联流程对照。

复核打断时，在会话历史中选择完整录制，从播放器旁的标记列表选择时间回听。可在「打断复核」中补记漏检、关联自动候选和标注结果。概览里的已判定条数排除待复核和证据不足的条目。零条候选也能导出 ZIP。后端把会话保存到 `data/recordings/interruptions/<session_id>/`，导出包包含音轨、样本和时间索引、事件、配置与标注。Pi 输出音轨取自设备提交回调，实际可听停声须用校准回环测量。

评估时固定音频和 TTS，分别回放纯停令、带改口或追问的打断、附和以及安静噪声，按预先标注的动作计算打断成功率、误停播率和有效停声 P50/P95。对追问同时核对只提交一次，并逐条检查提交内容是否保留完整意图。人工标注的试次是分母，完全漏检的样本也应计入。设备可听停声用校准后的回环录音测量。见 [Benchmark 实施手册](docs/live/VoiceAgent_Benchmark_v2.md)。

项目源码采用 [MIT License](LICENSE)。第三方模型、Pi 宿主及数据集遵循各自许可证。
