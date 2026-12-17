# MambaVoiceLab 历史归档

这里保留各阶段的原始方案、接口草案、预算与实验结论，便于追溯取舍。新开发从[文档索引](../README.md)进入，当前目标见[架构演变与下一阶段目标](../live/VoiceAgent_PRD.md)。

## V2 语音服务、Pi 扩展与实验工作台

| 历史资料 | 归档原因与当前入口 |
| --- | --- |
| [产品需求](v2/VoiceAgent_PRD.md) · [模块设计](v2/MODULES.md) | 早期聚焦独立语音服务和 Pi 任务会话，尚未覆盖本地双工与语音模型实验。见[架构演变](../live/VoiceAgent_PRD.md)和[代码入口](../../README.md#开发入口)。 |
| [技术栈](v2/TECH_STACK.md) · [通信协议草案](v2/PROTOCOL.md) | 保留初版资源预算、示例事件与规划接口。现行[模型说明](../../models/README.md)和[通信协议](../live/guides/PROTOCOL.md)按真实实现核对。 |
| [SenseVoice 技术混说微调与语料筛查](v2/ASR_OPTIMIZATION_ROADMAP.md) | 该批训练保留原版部署，实验结果见原文第 6 节。后续采用[开发与实验指南](../live/guides/DEVELOPMENT_AND_EXPERIMENTS.md)。 |
| [全 Qwen 方案第 1 至 6 节](v2/PI_ALL_QWEN_DESIGN.md) | 立项时预算为新增 5.5 GiB。实际部署和 MoE 对照见[第 7 节起的结果](../live/engineering/PI_ALL_QWEN_DUPLEX.md)。 |
| [V2 初期开发路线](V2_INITIAL_ROADMAP.md) · [Benchmark v1](VoiceAgent_Benchmark_v1.md) | 回放和发布验收改用 [Benchmark v2.1](../live/VoiceAgent_Benchmark_v2.md)。 |

旧版级联图记录当时的 Pi 会话，未覆盖之后的诊断、本地推测生成和语音直连路径。

- 初版时序图 [SVG](v2/voice-cascade-timeline.svg) · [PNG](v2/voice-cascade-timeline.png)
- 第二版时序图 [SVG](v2/voice-cascade-timeline-v2.svg) · [PNG](v2/voice-cascade-timeline-v2.png)
- 第二版执行图 [SVG](v2/voice-cascade-execution-v2.svg) · [PNG](v2/voice-cascade-execution-v2.png)

## V1 独立桌面助手

桌面应用最初承载独立对话、工具审批和语音输入。Pi 接管任务后，应用逐步转为算法观测、录制和诊断工作台。

[产品需求](v1/VoiceAgent_PRD_v1.md) · [技术栈](v1/TECH_STACK_v1.md) · [模块设计](v1/MODULES_v1.md) · [通信协议](v1/PROTOCOL_v1.md) · [开发指南](v1/DEVELOPMENT_v1.md)
