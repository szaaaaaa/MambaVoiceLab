# VoiceAgent V2 初期开发与实验路线

> 已归档。以下条目保留原始计划和目标值。当前可用入口见 [开发与微调实验指南](../live/guides/DEVELOPMENT_AND_EXPERIMENTS.md)，评测与验收见 [Benchmark v2.1](../live/VoiceAgent_Benchmark_v2.md)。

### Milestone 1：Pi `/voice` 热插拔扩展与 Python 原生音频守护落地（P0）
- [ ] 实现 `inference/audio_io.py`（WASAPI 16kHz 采集、24kHz 播放队列、Duck/Pause/Resume/Cancel 与精确硬件播放游标上报）及 `server.py` 的 `Controller + Observer` 广播协议。
- [ ] 新建 `packages/pi-voice` 标准 Pi Package，对接 `ExtensionAPI`（`/voice`、`Alt+V`、`message_update` 流式净化播报、`ctx.abort()` 语音打断、`before_agent_start` 已听前缀对齐）。
- [ ] 在本机二次开发 Pi Agent 中完成 `pi install d:/voice-agent/packages/pi-voice` 真机联调，实现连续 ≥20 轮免提对话与实时打断。

### Milestone 2：桌面算法实验与观测工作台升级（P0–P1）
- [ ] 将 `apps/desktop` 升级为四大专业实验视图：Observer 实时信号示波台、Checkpoint 热插拔面板、ASR/TTS 多模型 A/B 盲测实验台、实验报告与 Bad Case 回放器。
- [ ] 验证终端运行 Pi `/voice` 对话时，桌面工作台零干扰实时同步绘制 VAD 与 `CausalTurnGRU` 三头概率动态曲线。

### Milestone 3：流式 TTS 加速与 RTX 5070 全双工性能优化（P1）
- [ ] 搭建 WSL2 CUDA `FlashAttention-2` + `torch.compile` 推理环境并接入极速备选 TTS 引擎，将 `Qwen3-TTS-0.6B` 实时率从 Windows 原生 `RTF=5.01` 压降至 `< 0.85`（首包 `TTFA ≤ 350 ms`）。
- [ ] 输出优化前后 6 项核心指标实测对比报告（`OPT-01 ~ OPT-03`）。

### Milestone 4：ASR LoRA 微调、Turn Adapter 真人对话适配与 TTS 音色微调交付（P1）
- [ ] 基于云盘/流式语料完成中英混合技术口令 ASR LoRA 微调（`ASR-A0 ~ ASR-A3`），修复诸如 `"RTX 5070" → "RTX 577"` 等技术术语 Bad Cases 并通过通用集防遗忘门禁。
- [ ] 完成 `Qwen3-TTS` 目标说话人微调与 3s Zero-shot 强基线对照评测（`TTS-A0 ~ TTS-A3`），在桌面工作台完成双盲 MOS 评估。
- [ ] 扩展 `CausalTurnGRU` 在真实双通道对话/实采全双工打断样本上的微调评测（`TURN-A0 ~ TURN-A5`），固化全套可复现权重注册表与最终实验汇总报告。
