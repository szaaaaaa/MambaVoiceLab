# MambaVoiceLab 现行文档

**接续时先读[产品计划](product/PRODUCT_PLAN.md#当前版本与下一步)和[研究计划](research/EXPERIMENT_PLAN.md#当前决定与接续位置)。** 两者并行，分别维护排期和证据。跨线影响按[协作规范](../../AGENTS.md)当段同步。已实现的行为见 [Qwen4 实际通话结构](engineering/PI_ALL_QWEN_DUPLEX.md#qwen4-当前通话结构)，历史表征实验见 [E10](research/QWEN_E10.md)。

## 产品开发与试用 · product

| 文档 | 查什么 |
| --- | --- |
| [Mamba Voice 产品计划](product/PRODUCT_PLAN.md) | 版本状态、交付顺序、用户反馈、决策与更新规则 |
| [CU10 Windows 桌面助手](product/CU10_WINDOWS.md) | 持续会话验收场景、真实应用结果、未验证项与版本记录 |
| [CU09 隔离回归](research/CU09_MVP.md) | 原型与评测基线，限内嵌页面，保留原路径 |

## 研究计划与对照实验 · research

| 文档 | 查什么 |
| --- | --- |
| [研究主线实验计划](research/EXPERIMENT_PLAN.md) | 当前排期、对话七阶段、[本地电脑操作 CU01–CU08](research/EXPERIMENT_PLAN.md#全本地语音操控电脑)、[决策记录](research/EXPERIMENT_PLAN.md#决策记录)与[开源复现目标](research/EXPERIMENT_PLAN.md#开源复现目标) |
| [实验规范与记录模板](research/EXPERIMENT_PROTOCOL.md) | 谁在何时更新文档、开跑前的检查、[每部分完成后的复盘](research/EXPERIMENT_PROTOCOL.md#分段复盘)、结果归档、复算、淘汰与重启 |
| [CU05 持续看屏与增量视觉状态](research/CU05_VISION.md) | 分开测 Windows 采集与传输、变化区域选帧、视觉特征复用和 KV 缓存，列出各步的进入与停止条件 |
| [E14 数据扩充](research/E14_CORPUS.md) | 已核验 181,328 条拟合文本及 6,338 对真人语音和转写。[划分和读取方法](research/E14_CORPUS.md#如何用这批数据) |
| [E13 分层与多人同句](research/E13_LAYERS.md) · [真人复核](research/E13_LAYERS.md#b-真人同句结果) | 小语言模型第 1 层到 TTS 文字投影的同句检索从末层的 34/96 提高至 53/96，仍存在集中误选 |
| [E12 三模型表征对齐](research/E12_ALIGNMENT.md) · [真人复核](research/E12_TRANSFER.md) | Qwen3-ASR 到 Qwen3.5 的音频适配、LLM 到 Qwen3-TTS 的线性映射与跨音色同句检索 |
| [E11 同文异读](research/E11_PROSODY.md) | 陈述和确认问的配对设计、声学对照、选层和复核 |
| [CU01 静默规划](research/CU01_PLANNING.md) | 人工转写与 ASR 定稿对照、可用动作、误执行与停手条件 |
| [CU02 与 CU03](research/CU_ACTION_TESTS.md) | 固定计划的执行、回读和停手对照 |
| [CU05 与 CU04 视觉对照](research/CU_VISUAL_TESTS.md) | 固定界面上的选帧、缓存和结构化、全屏、局部与混合定位 |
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

新文档按用途放入对应子目录并在此登记。产品排期只在[产品计划](product/PRODUCT_PLAN.md)维护，研究排期只在[实验计划](research/EXPERIMENT_PLAN.md)维护。按[协作规范](../../AGENTS.md)保留评测手册和问题记录的路径，实验原始报告、日志和指标放入 `outputs/`。

[项目首页](../../README.md) · [历史实测](../README.md#历史实测与设计) · [归档设计](../archive/README.md)
