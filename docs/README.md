# VoiceAgent 文档索引

安装、启动和全双工语音链路见 [项目 README](../README.md)。制定微调实验时，先核对现有训练入口，再按 Benchmark 固定代码版本、模型配置和数据划分。

## 当前开发与评测

| 任务 | 阅读入口 |
|---|---|
| 规划微调、确认训练入口和数据要求 | [开发与微调实验指南](live/DEVELOPMENT_AND_EXPERIMENTS.md) · [数据目录](../data/README.md) |
| 执行本批 SenseVoice 微调、核对基线与登记结果 | [ASR 优化实验路线图与执行记录](live/ASR_OPTIMIZATION_ROADMAP.md) |
| 规划 Pi 全 Qwen 本地双工，核对一秒响应目标与 5.5 GiB 新增显存预算 | [全 Qwen 本地双工方案 3](live/PI_ALL_QWEN_DUPLEX.md) |
| 构建语料、跑组件 A/B 或 Pi 系统回放、制定验收 | [Benchmark v2.1](live/VoiceAgent_Benchmark_v2.md) |
| 查看语音链路设计、Pi 扩展与模块职责 | [产品需求](live/VoiceAgent_PRD.md) · [模块设计](live/MODULES.md) |
| 核对 WebSocket 事件、音频帧和 REST 接口 | [实时通信协议](live/PROTOCOL.md) |
| 配置本地运行环境与模型权重 | [技术栈与资源预算](live/TECH_STACK.md) · [本地模型目录](../models/README.md) |
| 查阅已知问题、修复和项目验证要求 | [问题记录](live/bugs.md) · [协作规范](../AGENTS.md) |

## 实测报告

报告和清单存放在 [`experiments/`](experiments/)，保留当时的版本、模型配置和数据，供复现与回归对照。

- [中文技术词 ASR](experiments/2026-12-03-technical-voice-benchmark.md) · [430 段语料 ASR 对照](experiments/2026-12-02-public-asr-benchmark.md)
- [实时输入与耳机模式](experiments/2026-12-01-b12-b13-realtime-input.md) · [实时打断、判停与首音](experiments/2026-12-01-b14-b15-voice-latency.md)
- [Turn Adapter 消融](experiments/turn_adapter_results.md) · [RTX 5070 四模型闭环](experiments/rtx5070_real_models_benchmark.md) · [RTX 5070 性能对比](experiments/rtx5070_perf_benchmark.md)

## 历史归档

[归档索引](archive/README.md)收录了已被替代的方案及对应的现行入口。

- [Benchmark v1.0 初版设计](archive/VoiceAgent_Benchmark_v1.md)
- [V2 初期开发与实验路线](archive/V2_INITIAL_ROADMAP.md)
- [V1 独立桌面语音助手规格](archive/v1/)
