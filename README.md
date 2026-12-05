# VoiceAgent

VoiceAgent 为 Pi Coding Agent 提供本地全双工语音交互，也提供独立的 Electron 实验工作台。你可以在 Pi 中免提对话或按键说话，在助手播报时插话，也可以在工作台查看 VAD 和判停信号、切换模型、比较识别结果和盲听合成语音。语音模型在本机运行，Agent 和语言模型由 Pi 宿主管理。使用在线模型提供商时，Pi 会按其配置发送对话内容。

[项目架构](#项目架构) · [Windows 快速开始](#windows-快速开始) · [在-pi-中使用语音](#在-pi-中使用语音) · [桌面实验工作台](#桌面实验工作台) · [开发与评测](#开发与评测)

## 项目架构

```mermaid
flowchart LR
    Mic["麦克风"] --> Audio["音频守护进程<br/>采集、重采样与播放队列"]
    Audio --> Inference["Python 推理内核<br/>Silero VAD · ASR · Turn Adapter"]
    Inference -->|"转写、轮次预测"| PiVoice["Pi /voice 扩展<br/>轮次裁决与播报控制"]
    PiVoice -->|"确认后的用户输入"| Agent["Pi Agent<br/>语言模型与工具调用"]
    Agent -->|"流式回复"| PiVoice
    PiVoice -->|"分句合成、打断取消"| TTS["本地 TTS"]
    TTS --> Audio
    Audio --> Output["耳机或扬声器"]
    Audio -->|"播放游标"| PiVoice
    Inference -->|"Observer WebSocket"| Desktop["Electron 实验工作台"]
    Desktop -->|"REST 查询、模型切换与 A/B"| Inference
```

1. **收音与识别。** Pi 通常以 `local_device` 模式接入，Python 音频守护进程通过 PortAudio 访问本机输入和输出设备。输入转换为 16 kHz 单声道 PCM，Silero VAD 判断人声起止，ASR 输出中间和最终转写。WebSocket 也支持 `ws_pcm`，供客户端直接传输 PCM。
2. **判停与接话。** 推理服务结合 VAD、转写和 CausalTurnGRU 特征预测提供判停信号。Pi 扩展用 [交互层](packages/interaction)判断用户是在继续说、附和、发出停止指令，还是开启新一轮。确认后的发言交给 Pi，短附和与停播指令可在语音层处理。
3. **流式回复与打断。** Pi 扩展将可朗读文本分句送给 TTS，音频进入播放队列。播放游标用于区分用户已经听到和还未听到的内容。确认打断时，扩展停止旧播报，并在后续对话中保留已播出的上下文。
4. **观测与实验。** 实时语音共用 `/ws/v1/voice`。控制器提交音频和控制事件，观察者订阅遥测。桌面工作台通过 REST 查询健康状态与模型注册表、发起模型 A/B，不占用 Pi 的本机音频控制权。

独立听写通过 `/v1/dictation/*` 录音或转写音频，返回文本供宿主填入输入框。实时会话通过 WebSocket 提交发言并处理助手播报。事件字段、会话标识及音频帧格式见 [实时协议](docs/live/PROTOCOL.md)。

| 目录 | 职责 |
| --- | --- |
| [inference/](inference) | FastAPI、音频设备、听写、ASR/TTS、轮次预测与模型注册 |
| [packages/pi-voice/](packages/pi-voice) | Pi 扩展入口、`/voice` 命令、快捷键、宿主事件与会话生命周期 |
| [packages/](packages) | 共享协议、音频队列、语音客户端、交互状态机、Agent 适配和指标 |
| [apps/desktop/](apps/desktop) | Electron 主进程、IPC 桥、React 实验工作台 |
| [training/](training) · [evaluation/](evaluation) | 离线微调与检查点注册、组件评分、系统回放和正式验收 |
| [configs/](configs) · [models/](models) · [docs/](docs) | 运行配置、本地权重约定、设计文档与实验报告 |

## Windows 快速开始

### 1. 安装依赖

准备 Git、Python 3.11、Node.js 22 或更新版本、麦克风和播放设备。使用 Pi 语音时，先安装 Pi CLI，并在宿主里配置可用的语言模型。Pi 的安装与配置见 [官方快速入门](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/quickstart.md)。

以下命令在 PowerShell 中运行。已有仓库时，从仓库根目录执行创建环境及安装命令。

```powershell
git clone --branch development https://github.com/szaaaaaa/VoiceAgent.git
Set-Location VoiceAgent
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[inference]" onnxruntime sherpa-onnx
npm ci
```

使用 NVIDIA GPU 时，按驱动和显卡选择 CUDA 版 PyTorch，再用 `& $py -c "import torch; print(torch.cuda.is_available())"` 检查。Windows 本机推理与 WSL2／云端训练的依赖组合见 [技术栈与性能预算](docs/live/TECH_STACK.md)。

### 2. 准备语音模型

下面准备 Whisper base 和 CPU 版 MeloTTS。首次下载需要网络，运行时从项目的 `models/` 读取权重。

```powershell
& $py -m scripts.download_asr_model --repo-id openai/whisper-base
& .\.venv\Scripts\hf.exe download csukuangfj/vits-melo-tts-zh_en --local-dir models/tts/onnx/vits-melo-tts-zh_en
```

[MeloTTS 模型页](https://huggingface.co/csukuangfj/vits-melo-tts-zh_en/tree/main)列出了所需文件。默认目录应有 `model.onnx`、`tokens.txt` 和 `lexicon.txt`。训练好的判停权重可放到 `models/turn_adapter/causal_gru_best.pt`。全新克隆不附带该权重，`/health` 里如果显示未训练的适配器，应按 [开发与微调实验指南](docs/live/DEVELOPMENT_AND_EXPERIMENTS.md)准备检查点后再做判停对比。

### 3. 启动并检查后端

在第一个终端运行以下命令，显式选择刚准备的模型。保持终端运行。

```powershell
$env:VOICE_AGENT_LOAD_HEAVY_MODELS = "1"
$env:VOICE_AGENT_ASR_ENGINE = "whisper_base"
$env:VOICE_AGENT_DEFAULT_TTS_ENGINE = "melo"
& .\.venv\Scripts\python.exe -m uvicorn inference.server:app --host 127.0.0.1 --port 8765
```

在另一个终端检查模型和设备。

```powershell
$health = Invoke-RestMethod http://127.0.0.1:8765/health
$health.models | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8765/v1/devices
```

检查 ASR 是否已实际加载、TTS 后端是否为 Melo，以及系统是否能列出麦克风和扬声器。`/health` 还提供模型预热、显存和播放回调状态。端口占用时，统一修改服务启动参数和客户端的 `VOICE_AGENT_WS_PORT`。

## 在 Pi 中使用语音

从仓库根目录将工作区中的扩展安装到 Pi。`pi --voice` 启动后立即进入免提模式。若希望手动开启，可以先运行 `pi`，再输入 `/voice on`。

```powershell
pi install (Resolve-Path .\packages\pi-voice).Path
pi --voice
```

| 命令 | 行为 |
| --- | --- |
| `/voice status` | 查看连接、交互模式和播放配置 |
| `/voice on` 或 `/voice handsfree` | 开启免提监听 |
| `/voice ptt` | 切到按键说话，按一次 `Alt+V` 开始，再按一次结束 |
| `/voice playback headphones` | 耳机模式，旁路外放的麦克风衰减和文本回声过滤 |
| `/voice playback speakers` | 外放模式，保留回声保护，也是初始模式 |
| `/voice asr whisper_base` | 切换识别引擎。另支持 `whisper_turbo`、`sensevoice` 和 `qwen3_asr` |
| `/voice engine melo` 或 `/voice engine qwen3` | 切换语音合成引擎 |
| `/voice speaker <名称>` | 选择当前 TTS 引擎支持的音色 |
| `/voice off` | 关闭语音模式 |

对话时先说一句短指令，确认转写送入 Pi、回复能正常播出。戴耳机后切到耳机模式，再在播报中说「停下」或提出下一条指令，检查播报与对话是否正确衔接。

回到仓库根目录，先用 `$py = ".\.venv\Scripts\python.exe"` 设置当前终端的 Python 路径。用 `& $py -m scripts.download_asr_model --all-compare` 可准备 Whisper Turbo、SenseVoice 和 Qwen3-ASR 权重，使用 Qwen3-ASR 时另装 `qwen-asr`。

如需使用 Qwen3-TTS，在配置好 CUDA 的环境中安装推理依赖并下载权重，再用 `/voice engine qwen3` 切换。

```powershell
& $py -m pip install qwen-tts
& .\.venv\Scripts\hf.exe download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --cache-dir models/hf_cache/hub
```

依赖组合和目录约定见 [技术栈](docs/live/TECH_STACK.md)和 [模型目录说明](models/README.md)。

## 桌面实验工作台

```powershell
npm run desktop
```

该命令先构建界面，再打开 Electron 工作台。工作台会复用已启动的健康后端，或启动本机服务。若要让桌面启动器启动并加载真实模型，使用 `npm run desktop:gpu`。首次运行真实模型前，先准备上述权重和依赖。要查看正在进行的语音会话，在工作台保持「Observer 旁路观测 Pi」，然后在 Pi 里开启 `/voice on`。要用自己的麦克风或 WAV 做对照，切到「Sandbox 独立实验」。

- **实时信号。** 查看麦克风、播放、VAD 和轮次概率，定位起音、句中停顿和误打断。
- **模型热切换。** 查看注册表、已加载检查点和资源状态，切换 ASR、TTS 或轮次策略。
- **A/B 对照。** 用同一条录音比较 ASR 转写，用同一段文字合成多个 TTS 候选并盲听。
- **实验回放。** 查看实验记录并回放失败录音，复现具体问题。

需要手动启动后端时，先完成快速开始的后端步骤，再运行 `npm run desktop` 即可。前端开发使用 `npm run gui`，Vite 监听 `127.0.0.1:5173`。

## 开发与评测

### 基础检查

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[inference,dev,eval]" onnxruntime sherpa-onnx
& $py -m pytest -q
npm test
npm run typecheck
```

在 Windows 上，TypeScript 的本地 WebSocket 集成测试从 `.venv\Scripts\python.exe` 启动后端。训练脚本见 [开发与微调实验指南](docs/live/DEVELOPMENT_AND_EXPERIMENTS.md)，模型与指标的提交要求见 [AGENTS.md](AGENTS.md)。

### Benchmark v2.1

```powershell
& $py -m evaluation.runner --mode system --suite core --baseline whisper_base:melo --candidate whisper_turbo:melo --out outputs/benchmark-system-ab
& $py -m evaluation.runner --mode component --suite tts --baseline melo --candidate qwen3 --out outputs/benchmark-tts-ab
```

系统回放需要本地 Whisper base、Whisper Turbo 和 Melo。TTS 组件对照还需要 Qwen3-TTS 权重，默认用 Whisper Turbo 做回环识别。ASR 组件对照使用 `--mode component --suite asr`，并用 `--corpus` 指定已准备的语料目录。语料构建、配对报告、留出验收和真机录音见 [Benchmark v2.1 实施手册](docs/live/VoiceAgent_Benchmark_v2.md#13-实施顺序与验收)。

改动前后固定输入、设备和无关配置，记录逐样本结果及差值。工程回归使用能量代理尾点与软件播放队列。发布验收使用人工复核的尾点和相应设备回环，分别报告扬声器或耳机的实际首音与停声时延。

## 延伸阅读

- [产品需求与交互场景](docs/live/VoiceAgent_PRD.md) · [模块接口](docs/live/MODULES.md) · [文档索引](docs/README.md)
- [公开 ASR 对照](docs/experiments/2026-12-02-public-asr-benchmark.md) · [RTX 5070 实测](docs/experiments/rtx5070_real_models_benchmark.md) · [问题记录](docs/live/bugs.md)
- [历史版本归档](docs/archive/README.md)

## 许可证

项目源码采用 [MIT License](LICENSE)。第三方模型、Pi 宿主及数据集遵循各自的许可证。
