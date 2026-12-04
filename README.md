# VoiceAgent

**本地全双工语音训练推理内核 · 热插拔 Pi `/voice` 语音扩展 · 桌面算法实验观测工作台**

VoiceAgent 用本地语音模型为 Pi Agent 提供实时对话，也支持在桌面工作台比较语音模型和交互策略。

1. **本地训练与推理**（`inference/`、`training/`、`evaluation/`）涵盖 Silero VAD、流式 ASR、CausalTurnGRU 轮次预测和流式 TTS。Windows 配置默认使用 Whisper base，支持简体中文转写。TTS 可用 Qwen3-TTS 或 MeloTTS ONNX。训练和模型配置见[开发与微调实验指南](docs/live/DEVELOPMENT_AND_EXPERIMENTS.md)。
2. **Pi 语音扩展**（`packages/pi-voice/`）提供免提对话、PTT、用户打断及播放进度同步。耳机模式允许播报期间正常拾音，外放模式保留回声保护。
3. **桌面工作台**（`apps/desktop/`）可旁路观测 Pi 会话的波形、VAD 与轮次概率，支持切换模型检查点、对比 ASR 转写、盲听 TTS 和回放失败录音。

---

## 三支柱系统架构

```text
┌────────────────────────────────────────────────────────────────────────────┐
│            本机二次开发 Pi Agent  ◄──热插拔挂载──►  packages/pi-voice        │
│       (/voice 开关 · Alt+V 快捷键 · 流式文本净化分句 · 播放游标打断对齐)       │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ ws://127.0.0.1:8765/ws/v1/voice
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│             Python 本地语音训练与实时推理内核 (inference / training / eval)    │
│  • 在线全双工：WASAPI 原生音频守护 + AEC ──► Silero VAD ──► 流式 ASR          │
│               ├──► Partial/Final 转写                                       │
│               └──► 冻结多层 Encoder 特征 ──► CausalTurnGRU (EOT/打断/附和)    │
│               句级可读文本 ──► 流式 Qwen3-TTS ──► 24kHz 播放队列与硬件游标     │
│  • 离线微调：Google Drive / HF streaming=True ──► ASR LoRA & TTS 音色微调    │
└───────────────────────────────────────▲────────────────────────────────────┘
                                        │ Observer 旁路遥测 & REST A/B 控制
┌───────────────────────────────────────┴────────────────────────────────────┐
│                桌面算法实验与观测工作台 (apps/desktop · Electron)             │
│   实时 VAD/GRU 三头概率示波器 │ Checkpoint 热切换 │ A/B 盲测台 │ BadCase 回放 │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 快速开始

以下命令在仓库根目录执行。Windows 本机开发使用 Python 3.11 或更新版本和 Node.js 22 或更新版本。先按[技术栈与性能预算规范](docs/live/TECH_STACK.md)准备 `.venv`、推理依赖和本地模型，再运行 `npm ci` 安装桌面依赖。

### 1. 启动本地 Python 语音内核

```powershell
.\.venv\Scripts\python.exe -m uvicorn inference.server:app --host 127.0.0.1 --port 8765
```

### 2. 将 `/voice` 挂载到 Pi Agent

```powershell
pi install (Resolve-Path .\packages\pi-voice).Path
pi --voice
```

在 Pi 内运行 `/voice status` 查看连接状态。免提用 `/voice handsfree`，按键说话用 `/voice ptt` 和 `Alt+V`。使用耳机时运行 `/voice playback headphones`，换回扬声器时运行 `/voice playback speakers`。扬声器是默认配置。

### 3. 打开桌面算法实验与观测工作台

```powershell
npm run desktop
```

使用桌面启动脚本加载 GPU 模型时，运行 `npm run desktop:gpu`。

---

## 回归评测

按受影响模块选择评测。改动前后使用同一份输入和设备，固定本次对照范围之外的模型与参数，保存逐样本结果、差值和配对区间。语料构建、复跑命令及正式验收见 [Benchmark v2.1](docs/live/VoiceAgent_Benchmark_v2.md#13-实施顺序与验收)。

| 入口 | 主要用途 |
|---|---|
| `python -m evaluation.runner --mode component --suite asr --baseline whisper_base --candidate qwen3_asr --corpus outputs/ascend-zh-mixed-v1 --out outputs/benchmark-asr-ab` | 比较中英混说 MER、术语召回、误报和解码耗时。先按方案准备 ASCEND 验证集。 |
| `python -m evaluation.runner --mode component --suite tts --baseline melo --candidate qwen3 --out outputs/benchmark-tts-ab` | 对同一批中文技术回复比较首包、RTF 和回转识别结果。正式盲听使用独立留出文本。 |
| `python -m evaluation.runner --mode system --suite core --baseline whisper_base:melo --candidate whisper_turbo:melo --out outputs/benchmark-system-ab` | 在固定软件回放中比较 Pi 判停、打断、附和和首音。 |
| `python -m evaluation.asr.replay_realtime --corpus outputs/asr-realtime-corpus --out outputs/asr-replay.json` | 回放 7 条合成语音，检查空闲后起音、中英混说、弱音及句中停顿。首次生成素材需要本地 MeloTTS，推理需要本地 Whisper 与 Silero VAD。 |
| `npm test -- tests/ts/pi-voice.test.ts` | 验证 Pi 控制器的打断、附和和耳机与扬声器模式。 |
| `python -m evaluation.end_to_end.run_real_4model_benchmark` | 检查本地四模型同卡运行、语音回环和显存。 |

回放脚本使用软件音频输入。测量扬声器或耳机上的实际停声时间需要设备回环。现有合成样本中的前后差值和限制见[实时输入与耳机模式回归报告](docs/experiments/2026-12-01-b12-b13-realtime-input.md)。

---

## 仓库目录结构

```text
VoiceAgent/
├── inference/               # 本地语音推理与 WASAPI 音频守护内核 (VAD / ASR / TurnGRU / TTS)
├── training/                # 云端流式训练与微调流水线 (ASR LoRA / Turn Adapter / TTS Speaker)
├── evaluation/              # 模块指标评测、全双工场景回放与 GPU 性能基准套件
├── packages/
│   ├── pi-voice/            # 热插拔 Pi Package 语音扩展 (/voice 命令、快捷键与宿主生命周期钩子)
│   ├── protocol/            # WebSocket 消息信封、二进制帧编解码与三级 ID 防串台校验
│   ├── speech/              # 语音服务客户端、可读文本净化器与自适应句级缓冲器
│   ├── interaction/         # 混合轮次状态机、6 类交互裁决与三账本播放进度对齐
│   ├── metrics/             # 端到端分阶段延迟、RTF 与 GPU 显存遥测采集
│   ├── audio/               # WebAudio 采集与播放组件 (服务桌面工作台回放与试听)
│   └── agent/               # 离线单测与工作台独立冒烟用轻量 Mock Agent 桩
├── apps/
│   └── desktop/             # 桌面算法实验与观测工作台 (Electron + React + TypeScript)
├── configs/                 # 运行时与实验超参数配置
├── models/                  # 本地模型缓存与检查点目录，约定见 models/README.md
└── docs/                    # 项目文档中心
    ├── live/                # [权威依据] V2.0 PRD 与现行全套技术/协议/实验规范
    ├── experiments/         # RTX 5070 实测基准、Turn Adapter 消融报告与 JSON 快照
    └── archive/v1/          # 已归档的 V1.0 独立桌面助手阶段历史文档
```

---

## 文档导航

### 现行权威文档（`docs/live/`）

| 文档 | 内容说明 |
|---|---|
| **[产品需求文档 (PRD V2.0)](docs/live/VoiceAgent_PRD.md)** | 三支柱重构定位、6 类全双工轮次交互、FR-01~FR-20 需求矩阵、四大微调与推理优化实验体系 |
| **[技术栈与性能预算规范](docs/live/TECH_STACK.md)** | Python WASAPI 双模式音频决策、Win CUDA 12.8 vs WSL2/AutoDL 环境分工、RTX 5070 显存实测与 TTS 加速路线 |
| **[模块功能与接口设计](docs/live/MODULES.md)** | `packages/pi-voice` 扩展契约、共享 TS 核心包、桌面实验工作台四大面板与 Python 训练推理接口 |
| **[实时通信与实验协议](docs/live/PROTOCOL.md)** | `Controller + Observer` 双角色 WebSocket 协议、三级 ID 隔离、REST 模型热插拔与 A/B 盲测接口 |
| **[开发与微调实验指南](docs/live/DEVELOPMENT_AND_EXPERIMENTS.md)** | 本地命令速查、Pi 插件软链热挂载、Google Drive / HF `streaming=True` 数据规范与 AutoDL 微调清单 |
| **[VoiceAgent Benchmark v2.1](docs/live/VoiceAgent_Benchmark_v2.md)** | 中英混说语料、组件 A/B、系统回放和独立验收 |
| **[文档中心总索引](docs/README.md)** | 按研发任务划分的阅读路径与四大架构红线速查 |

### 实验报告与历史归档

- **实测实验报告（`docs/experiments/`）**：
  - [RTX 5070 8GB 四模型同卡真实闭环实测报告](docs/experiments/rtx5070_real_models_benchmark.md)
  - [CausalTurnGRU 轮次预测基线对比与消融实验报告](docs/experiments/turn_adapter_results.md)
  - [本地推理管线优化前后性能基准](docs/experiments/rtx5070_perf_benchmark.md)
- **历史归档（`docs/archive/`）**：
  - [V1 归档说明与版本演进对照表](docs/archive/README.md)

---

## 许可证与合规声明

本仓库源码采用 [MIT License](LICENSE) 开源。所引用的第三方预训练模型（NVIDIA Nemotron、OpenAI Whisper、Qwen3-TTS、Silero VAD）、宿主扩展接口（Pi Coding Agent）及公开研究数据集各自遵循其原始许可证条款。
