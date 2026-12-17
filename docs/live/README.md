# MambaVoiceLab 现行文档

**接续研究先看[当前决定与接续位置](research/EXPERIMENT_PLAN.md#当前决定与接续位置)**，按方向进入实验页核对冻结条件和运行记录。已实现的行为见 [Qwen4 实际通话结构](engineering/PI_ALL_QWEN_DUPLEX.md#qwen4-当前通话结构)，历史表征实验见 [E10](research/QWEN_E10.md)。

## 研究计划与对照实验 · research

| 文档 | 查什么 |
| --- | --- |
| [两条研究线的实验计划](research/EXPERIMENT_PLAN.md) | 当前排期、对话七阶段、[本地电脑操作 CU01–CU08](research/EXPERIMENT_PLAN.md#全本地语音操控电脑)、[决策记录](research/EXPERIMENT_PLAN.md#决策记录)与[开源复现目标](research/EXPERIMENT_PLAN.md#开源复现目标) |
| [实验规范与记录模板](research/EXPERIMENT_PROTOCOL.md) | 谁在何时更新文档、开跑前的检查、结果归档、复算、淘汰与重启 |
| [E11 同文异读](research/E11_PROSODY.md) | 陈述和确认问的配对设计、声学对照、选层和复核 |
| [CU01 静默规划](research/CU01_PLANNING.md) | 人工转写与 ASR 定稿对照、可用动作、误执行与停手条件 |
| [E10 全 Qwen 链路](research/QWEN_E10.md) | ASR 后端核对、编码层停顿实验、Qwen4 提示与实际播报对照 |
| [E02 语音特征与文字输入对照](research/E01_E02.md) | 同一语言模型上的 Rush 复现、Pi 选项、依赖和实验局限，含 E01 停止原因 |

## 部署与工程实测 · engineering

| 文档 | 查什么 |
| --- | --- |
| [Pi 本地双工与全 Qwen 实测](engineering/PI_ALL_QWEN_DUPLEX.md) | 当前文字链路、CPU 与 GPU 分工、4B 与 MoE 选型、资源占用 |
| [全 Qwen 链路算子总图](engineering/qwen-chain-operators.svg) · [本地缩放浏览](engineering/qwen-chain.html) · [LaTeX 源码](engineering/qwen-chain-formulas.tex) | 从麦克风到播放的 15 个区域，含 120 步运算、逐式符号说明、5 个手算示例和 5 组通用记号 |
| [Qwen3-ASR 逐算子拆解](engineering/QWEN3_ASR_OPERATORS.md) · [矢量图](engineering/qwen3-asr-operators.svg) | 从 25,600 个采样点到首个转写 token，逐层核对张量、权重、残差和 KV |
| [Qwen4-35B-A3B 逐算子拆解](engineering/QWEN4_OPERATORS.md) · [矢量图](engineering/qwen4-operators.svg) | 四路残差、哈希查表、30 层递推、10 层注意力、专家路由和缓存容量 |
| [Qwen3-TTS 逐算子拆解](engineering/QWEN3_TTS_OPERATORS.md) · [矢量图](engineering/qwen3-tts-operators.svg) | 从语段提示到单帧 16 个编码，追踪跨帧反馈、波形解码和分包 |
| [E06–E08 首音延迟](engineering/QWEN4_E06_E08.md) | 分阶段计时、并行调度与首段合成的对照结果 |
| [E09 轮次判断与增量合成](engineering/QWEN4_E09.md) | 句中停顿、打断、附和与增量合成，实验选项默认关闭的原因 |

## 开发与接入 · guides

| 文档 | 查什么 |
| --- | --- |
| [开发与实验指南](guides/DEVELOPMENT_AND_EXPERIMENTS.md) | 开发环境、Pi 扩展挂载、数据准备、训练入口和测试命令 |
| [会话协议与代码入口](guides/PROTOCOL.md) | 会话、音频传输、识别预览、播放和取消 |

## 项目总览与共用规范

| 文档 | 查什么 |
| --- | --- |
| [架构演变与项目目标](VoiceAgent_PRD.md) | 历史决策、部署指标、已有证据和算力边界 |
| [Benchmark v2.1](VoiceAgent_Benchmark_v2.md) | 固定语料、模块评测、系统回放和真机验收 |
| [问题记录](bugs.md) | 按语音环节查现象，按编号查根因和修复 |

新文档按用途放入对应子目录并在此登记。研究排期只在[实验计划](research/EXPERIMENT_PLAN.md)维护。按[协作规范](../../AGENTS.md)保留评测手册和问题记录的路径，实验原始报告、日志和指标放入 `outputs/`。

[项目首页](../../README.md) · [历史实测](../README.md#历史实测与设计) · [归档设计](../archive/README.md)
