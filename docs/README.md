# MambaVoiceLab 文档索引

先从[项目 README](../README.md)选择对话方式。要了解哪些能力已在本地验证，依次查看[架构演变与下一阶段目标](live/VoiceAgent_PRD.md)、[本地双工对照](live/PI_ALL_QWEN_DUPLEX.md)和 [E01 / E02 实验记录](live/E01_E02.md)。

## 当前开发与评测

| 任务 | 入口 |
| --- | --- |
| 查阅架构变化、Qwen4 对照、资源目标和 E01–E05 顺序 | [项目目标与演变](live/VoiceAgent_PRD.md) |
| 准备本地模型，选择标准、全 Qwen、Ling 或 Qwen4 | [模型目录](../models/README.md) · [部署与实测](live/PI_ALL_QWEN_DUPLEX.md) |
| 核对 EdgeIn、Rush 的依赖、体验步骤和验证状态 | [E01 / E02](live/E01_E02.md) |
| 追踪会话、识别预览、合成、播放和取消 | [协议与代码入口](live/PROTOCOL.md) · [开发目录](../README.md#开发入口) |
| 配置环境、挂载 Pi 扩展、准备训练 | [开发与实验指南](live/DEVELOPMENT_AND_EXPERIMENTS.md) · [数据目录](../data/README.md) |
| 固定语料、组件 A/B、系统回放与验收 | [Benchmark v2.1](live/VoiceAgent_Benchmark_v2.md) · [协作规范](../AGENTS.md) |
| 核对故障现象、根因和修复记录 | [问题记录](live/bugs.md) |

## 历史实测与设计

[实测报告目录](experiments/)保留当时的模型配置、样本范围和测量方式。新报告、日志和指标按项目约定存入本机 `outputs/`，表中有记录的结果可用于历史对照。

- **接话与打断** · [实时输入与耳机模式](experiments/2026-12-01-b12-b13-realtime-input.md) · [打断、判停与首音](experiments/2026-12-01-b14-b15-voice-latency.md) · [Turn Adapter 消融](experiments/turn_adapter_results.md)
- **语音识别** · [四模型比较](experiments/2026-12-02-asr-4model-compare.md) · [公开语料](experiments/2026-12-02-public-asr-benchmark.md) · [Qwen3-ASR](experiments/2026-12-02-qwen3-asr-benchmark.md) · [中文技术词](experiments/2026-12-03-technical-voice-benchmark.md) · [SenseVoice 微调](archive/v2/ASR_OPTIMIZATION_ROADMAP.md)
- **早期资源测量** · [RTX 5070 四模型闭环](experiments/rtx5070_real_models_benchmark.md) · [性能对照](experiments/rtx5070_perf_benchmark.md)

[归档索引](archive/README.md)保留 V1 独立助手、V2 初期规格、旧级联图、全 Qwen 立项与早期评测方案。
