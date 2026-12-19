# MambaVoiceLab 开发与实验指南

安装与启动见[项目 README](../../../README.md)。Pi CLI 任务会话使用下方的扩展挂载流程。配套 Windows Pi Desktop 的本地双工按需启动独立服务，见[模型文件](../../../models/README.md)、[通信协议](PROTOCOL.md)和[实测记录](../engineering/PI_ALL_QWEN_DUPLEX.md)。

Mamba Voice 版本开发按[产品计划](../product/PRODUCT_PLAN.md#维护规则)记录交付和反馈。研究与产品并行，涉及双方时同步记录各自结论。

先核对[当前通话结构](../engineering/PI_ALL_QWEN_DUPLEX.md#qwen4-当前通话结构)，研究状态以[实验计划](../research/EXPERIMENT_PLAN.md)为准。两条研究线按[实验规范](../research/EXPERIMENT_PROTOCOL.md)完成设计、冻结、运行、复算和取舍。[E02 输入对照](../research/E01_E02.md)提供已完成的参考实验。工程调优单独记录。

---

## 1. 本地开发环境与常用命令速查

> **Windows PowerShell 5.1 终端注意**：旧版 PowerShell 不支持 `&&` 连接符与 `< $null` 输入重定向，串联命令请统一使用 `;` 并配合 `$LASTEXITCODE` 检查。

### 1.1 环境核验与服务启动

| 场景 | 标准命令（仓库根目录 `d:\voice-agent`） | 说明 |
|---|---|---|
| **核对独显与 PyTorch** | `.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"` | 记录实际版本、GPU 名称和 BF16 支持。TensorRT 引擎需与运行环境匹配。 |
| **启动本地 Python 语音内核** | `.\.venv\Scripts\python.exe -m uvicorn inference.server:app --host 127.0.0.1 --port 8765` | 同时服务 Pi `/voice` 插件与桌面实验观测工作台 |
| **启动桌面算法实验观测工作台** | `npm run desktop` | 构建界面并启动 Electron |
| **TypeScript 全量类型检查与测试** | `npm run typecheck; npm test` | 校验共享包、`pi-voice` 插件与工作台代码 |
| **Python 静态检查与单元测试** | `.\.venv\Scripts\ruff.exe check .; .\.venv\Scripts\mypy.exe inference training evaluation; .\.venv\Scripts\pytest.exe` | 确保代码规范、类型注解与流式因果断言全部通过 |

---

## 2. 将 `/voice` 热插拔集成到本机二次开发 Pi Agent

无需修改本机二次开发 Pi Agent 的任何核心代码，支持以下两种挂载方式：

### 2.1 临时挂载调试（单次会话生效）
```powershell
pi -e (Resolve-Path .\packages\pi-voice).Path
```

### 2.2 持久路径软链安装（推荐日常使用）
```powershell
pi install (Resolve-Path .\packages\pi-voice).Path
```
- 该命令会将本地包路径写入 `~/.pi/agent/settings.json`（若仅希望在特定项目启用，加 `-l` 写入 `.pi/settings.json`）。
- 修改 `packages/pi-voice` 代码后，无需重新安装，直接在正在运行的 Pi 会话中输入 **`/reload`** 即可热重载最新逻辑。
- **常用交互指令**：
  - `/voice on` / `/voice off`：开启或关闭全双工免提语音模式；
  - `/voice ptt`：切换为按键说话，按一次 `Alt+V` 开始，按第二次结束；
  - `/voice status`：查看连接、语音模式、播放配置和合成引擎；
  - `pi --voice`：启动 Pi 时直接激活语音监听。

---

## 3. 数据目录与流式读取

所有本地数据一律按 [数据目录规范](../../../data/README.md) 分类存入 `D:\voice-agent\data`。运行采集、训练或评测时，使用命令参数指定相应目录。报告、指标和日志保存在 `outputs/`。

1. 自采项目使用 `data/recordings/<录制项目>/`。从仓库根目录运行 `& .\scripts\record-dataset.cmd`，录音与标注会按用途保存到 `data/recordings/personal-asr/`。其他录制项目可通过 `--root` 指定路径。
2. 公开语料下载归档到 `data/raw/<来源>/`。按需读取时，可以使用 `training/storage.py` 的 Hugging Face 流式接口。生成的样本、特征或划分清单分别保存到 `data/processed/` 和 `data/splits/`。
   ```python
   from datasets import Audio, load_dataset

   ds = load_dataset(
       "BertilBraun/voice-light-synthetic-audio",
       split="train",
       streaming=True,
   ).cast_column("audio", Audio(sampling_rate=16000))
   ```
3. Benchmark 音频、标注和清单按模块存入 `data/eval_sets/`，构建和评分命令见 [评测手册](../VoiceAgent_Benchmark_v2.md)。
4. 支持 `VOICE_AGENT_DATA_ROOT` 的脚本在本地运行时使用 `$env:VOICE_AGENT_DATA_ROOT = (Resolve-Path .\data).Path`。Google Drive 备份及 AutoDL 数据目录沿用 `data/` 内的相对层级。模型权重按 `models/` 的约定管理，数据和模型文件由 Git 忽略规则排除。

---

## 4. 微调入口与验收

[ASR LoRA 脚本](../../../training/asr/run_lora_autodl.py)和 [TTS 音色适配脚本](../../../training/tts/run_speaker_autodl.py)当前支持两条路径。带 `--smoke-test` 时用小型替代模型检查梯度和文件导出。常规路径验证数据流读取，返回 `stream_ready`。正式微调还需接入实际模型的训练循环、验证和权重导出。

规划或执行正式微调时，按以下条件验收。

1. **数据隔离。** 冻结训练、验证和留出测试清单，按 `session_id` 或 `speaker_id` 分组隔离。
2. **本地验证。** 在上云前用少量样本跑通实际训练入口的前向、反向、评估和权重导出。改动流式特征或 Turn Adapter 时运行 `verify_streaming_causality`。
3. **固定基线。** ASR 同时报告领域指标和通用集 WER。TTS 使用同输入、同音色条件与零样本克隆基线作盲听对照。固定代码版本、语料和配置，用 [Benchmark v2.1](../VoiceAgent_Benchmark_v2.md)记录对照结果。
4. **云端运行。** Colab 每月 200 CU，AutoDL 总额度 100 元。先用本机做小样本测量，核对数据权限、显存和吞吐后估算费用。云端任务结束后关闭实例，核对权重、配置和报告，再归档实验结果。

[V2 初期开发与实验路线](../../archive/V2_INITIAL_ROADMAP.md)已归档。
