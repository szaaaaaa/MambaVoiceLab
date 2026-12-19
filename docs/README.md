# MambaVoiceLab 文档索引

## 当前工作

- 查看 [Mamba Voice 产品计划](live/product/PRODUCT_PLAN.md)，核对 Windows 版本、实机验收、交付与用户反馈。
- 使用 Pi 语音功能，见[项目 README](../README.md)和[模型目录](../models/README.md)。
- 查看[自然语音对话与本地电脑操作的实验计划](live/research/EXPERIMENT_PLAN.md)，了解两个研究方向各自的进度、对照和下一步。开跑前核对[实验规范与记录模板](live/research/EXPERIMENT_PROTOCOL.md)。
- 查找研究记录、工程实测、开发指南和评测规范，见[现行文档分类索引](live/README.md)。

## 历史实测与设计

[实测报告目录](experiments/)保留当时的模型配置、样本范围和测量方式。新报告、日志和指标按项目约定存入本机 `outputs/`，表中有记录的结果可用于历史对照。

- **接话与打断** · [实时输入与耳机模式](experiments/2026-12-01-b12-b13-realtime-input.md) · [打断、判停与首音](experiments/2026-12-01-b14-b15-voice-latency.md) · [Turn Adapter 消融](experiments/turn_adapter_results.md)
- **语音识别** · [四模型比较](experiments/2026-12-02-asr-4model-compare.md) · [公开语料](experiments/2026-12-02-public-asr-benchmark.md) · [Qwen3-ASR](experiments/2026-12-02-qwen3-asr-benchmark.md) · [中文技术词](experiments/2026-12-03-technical-voice-benchmark.md) · [SenseVoice 微调](archive/v2/ASR_OPTIMIZATION_ROADMAP.md)
- **早期资源测量** · [RTX 5070 四模型闭环](experiments/rtx5070_real_models_benchmark.md) · [性能对照](experiments/rtx5070_perf_benchmark.md)

[归档索引](archive/README.md)保留 V1 独立助手、V2 初期规格、旧级联图、全 Qwen 立项与早期评测方案。
