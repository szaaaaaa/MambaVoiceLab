# VoiceAgent Benchmark v2.1 · 组件调优与系统组合评测

> 最终设计版 · 2026-12-03。已按 [development@e49ee87](https://github.com/szaaaaaa/MambaVoiceLab/commit/e49ee873e4d9ee48e7b9cd75e781495a8deaf43e) 核对源码、现有数据和历史产物。首个交付是一次 ASR A/B，覆盖组件指标和真实 Pi 控制器的系统回归。第 13 节列出实施验收项。

项目数据按 [数据目录规范](../../data/README.md) 分类存放。原始公开分片和归档进 `data/raw/`，自采录音和标注进 `data/recordings/`，固定评测语料和回环音频进 `data/eval_sets/`。独立报告用 `outputs/`，同一命令同时生成音频和报告时用 `data/eval_sets/<模块>/runs/`。实测记录中的路径指向已归档的文件。

## 1. 目标与架构

**采用一套统一 Benchmark 框架，内部包含组件级专项评测、固定系统回归和候选组合评测。** 现阶段以方案 A（组件级算法 Benchmark）为主，复用方案 B 的静态交互测试作为系统回归，暂不建设方案 C 的动态多轮 Agent 任务评测框架。

目标是在 RTX 5070 Laptop 8 GB 设备上，找到适合中文技术对话（中文为主，嵌入英文术语）的高质量、低延迟、资源可控的组件组合。每次单项优化回答：组件本身改善多少？用户整体体验改善多少？代价是什么？证据是否足以支持替换？

```mermaid
flowchart TD
    A[统一 Benchmark Runner] --> B[Component 专项评测]
    A --> C[System 固定系统回归]
    A --> D[Combination 候选组合]
    B --> E[候选组件与配置]
    E --> C
    C --> D
    D --> F[Pareto 筛选与盲听]
    F --> G[独立验收]
    B --> H[统一数据清单、回放、评分、统计与报告]
    C --> H
    D --> H
```

| 运行模式 | 被测对象 | 主要问题 | 使用时机 |
|---|---|---|---|
| `component` | 单个组件，固定接口输入 | 本身的质量、速度、资源是否改善 | 模型筛选、微调、参数或引擎修改 |
| `system` | 完整语音链路，单一配置项改变 | 下游体验、延迟、错误和资源发生什么变化 | 每次有效候选改动后 |
| `combination` | 多个兼容候选组件的组合 | 同卡运行及接口耦合后哪套配置更好 | 有足够候选后集中运行 |

三个模式共用数据管理、事件协议、运行环境控制、评分器和报告；专项数据不必相同。`component/system/combination` 是评测范围，`offline/fast_replay/realtime/hardware` 是输入与执行方式，两者正交。组合实验不是单变量实验，必须通过相邻配置或固定其他因子的对照来归因。

不采用综合加权总分。先通过正确性及资源门禁，再以 MER、TTS 质量、可听延迟、误截断、打断可靠性等多目标指标筛选候选；最后依据实际使用偏好和盲听决定部署配置。

## 2. development 分支现有基础与必要修正

源码以远端 [development@e49ee87](https://github.com/szaaaaaa/MambaVoiceLab/tree/e49ee873e4d9ee48e7b9cd75e781495a8deaf43e) 为准。502 条回归音频及历史报告已在本机核对，模型权重和语料缓存按机器准备。

| 现有入口 | 可复用能力 | v2 改造要求 |
|---|---|---|
| `evaluation/asr/replay_realtime.py` | 7 个硬编码用例；20 ms PCM、WebSocket、解码次数和长度、VAD/ASR 事件 | Manifest 驱动；保留快速回放，新增墙钟实时回放；解耦 Whisper 专用内部 hook 和数据生成 |
| `inference/dictation.py`、`/v1/dictation/transcribe` | 独立录音转写，不依赖 TurnGRU/TTS | 隔离 ASR 评测入口；记录转写模式，不能拿录音转写延迟当流式延迟 |
| `evaluation/asr/metrics.py`、`evaluation/asr/qwen3_benchmark.py` | CER/WER、指令准确率、RTF、旧单术语命中、冻结语料逐条对照 | MER、逐次术语召回与误报、真人技术集、稳定 partial、TTFS |
| `evaluation/end_to_end/run_voice_reply_replay.py` | 真实节奏 PCM、Python WebSocket、固定回复和软件播出 | 保留作内核基准。正式系统回归加入生产 Pi 控制器和语音尾点标注 |
| `evaluation/tts/metrics.py` | 回转 CER/WER、SIM、TTFA、RTF | 固定外部评分器、混说发音、盲听、流式长文本 |
| `inference/runtime_manager.py` | 模型注册、热切换、ASR/TTS A/B 接口 | 候选适配、配置与实际 backend 校验、失败回滚；切换后检查资源残留 |
| `inference/tts/sherpa_onnx_tts.py`、`inference/tts/qwen3_trt_tts.py` | Melo ONNX 和独立 TensorRT 实现。运行时可切换 Melo 与 Qwen3 | TensorRT 先验证独立 TTS 的质量、速度、流式接口和取消行为，再纳入系统候选 |
| `evaluation/turn_taking/metrics.py`、`packages/interaction/turn-manager.ts` | EOT 指标，五种策略 | 事件级判停、真实结束标注、边界测试；确认策略接入实际路径 |
| `evaluation/interruption/metrics.py`、`tests/ts/pi-voice.test.ts` | 取消召回、附和误取消、控制器回放 | 保留确定性测试，新增真实 PCM 到播放停止的链路 |
| `packages/pi-voice/src/voice-session.ts` | VAD 避让、回声过滤、取消及已听上下文 | 修正时间戳与完整端到端日志 |
| `inference/audio_io.py` | 本地采集、播放、耳机/外放模式 | 软件队列、音频端点及硬件输出分层测量 |
| `packages/metrics/index.ts`、`evaluation/end_to_end/benchmark.py` | 延迟统计、资源遥测、S01–S10、实验 Manifest | 统一时间轴、失败统计、原始样本级结果、配对区间 |
| `run_gpu_benchmark.py`、`run_real_4model_benchmark.py` | 模拟与四模型同卡性能测试 | 保留冒烟用途；另做真实系统指标，禁止人为加常数代替延迟 |
| `packages/interaction/speculative.ts` | 推测候选管理、确认和废弃 | 当前默认配置关闭；主会话接入需验证，未接入前标为 N/A |

### 2.1 已有 B12/B13 实验是首版回归的种子

[2026-12-01 B12/B13 实验报告](https://github.com/szaaaaaa/MambaVoiceLab/blob/0e017d55cb402fdb5a2bb514de612b35f8fc03c0/docs/experiments/2026-12-01-b12-b13-realtime-input.md) 记载：空闲 20 秒后首次解码输入由 20,180 ms 降至 620 ms，解码次数 38→10，平均 decode RTF 3.68721→0.93135；技术词召回 1/3 不变，弱音指令准确率 1/2 不变；控制器取消召回 1/2→2/2。以上是仓库历史报告值，不是本次重新实测。

- 现有 replay 使用 headless、TestClient、固定合成样本，发送帧没有按真实时间节流，`pts_ms` 是音频时间而非墙钟测量。快速模式适合因果与输入污染回归；不能将其解码/事件时间直接宣称为用户可听延迟。
- `technical_recall()` 仅覆盖 encoder、transformer，按关键词存在性计分，不能替代混合序列对齐。现有 7 个例子适合作为 smoke/bad case，不足以估计泛化能力。
- 控制器回放使用已标注的 `asr.final`，取消命令 dispatch 延迟不包含 VAD、ASR、音频缓冲或设备停止时间。
- `voice-session.ts` 在提交 final 时同时设置 `speechEndMs` 与 `turnCommitMs`，漏掉了真实语音结束到 final/commit 的等待；播放游标也不等于实际硬件输出。必须新增独立真实时间锚点。
- 当前 `smart_turn` 是项目内的启发式实现。评测启动应核对实际 backend、权重、设备与回退状态。
- 缺失指标返回 `null`，记录缺失原因、分母和有效数，不得以 0 或 1 冒充实测。未启用的功能不参加候选排名。

现有复测入口（仓库已实现，不是拟议新 CLI）：

```powershell
python -m evaluation.asr.replay_realtime --corpus 'data/eval_sets/asr/asr-realtime-corpus' --out 'outputs/kernel-replay.json'
$env:VOICE_AGENT_REPLAY_REPORT="1"
npm test -- tests/ts/pi-voice.test.ts
```

注意：旧脚本遇到缺失音频会生成 Melo 样本。正式回归应先冻结缓存、只读加载；不要在比较过程中重新生成。

### 2.2 运行时配置与特征契约

- Benchmark 在独立进程显式设置 `VOICE_AGENT_ASR_ENGINE`、`VOICE_AGENT_DEFAULT_TTS_ENGINE` 与 `VOICE_AGENT_PRELOAD_HEAVY_MODELS=0`，并核对实际重模型模式。默认重模型启动可依据缓存和环境变量选择 SenseVoice 与 Melo。后台任务可预热 Qwen3-TTS；ASR 预加载先驻留 CPU，激活后才迁移到目标设备。评测仅预热配置所需组件，并记录进程实际驻留的模型。若自动启动仍装载额外模型，该轮须标为共享运行时测量，单模型资源对比须在隔离进程重跑。实际 backend、模型修订、设备、精度或回退状态与声明不符时，该轮失败。[运行时](https://github.com/szaaaaaa/MambaVoiceLab/blob/e49ee87/inference/runtime_manager.py#L123) · [ASR CPU 预加载](https://github.com/szaaaaaa/MambaVoiceLab/blob/e49ee87/inference/asr/nemotron_streaming.py#L372)
- 无 encoder 特征时，ASR 以 `acoustic_logmel` 标签提供当前帧的 128 维 FFT 对数谱给当前 checkpoint。80 维声学 checkpoint 是另一个模型。现有消融脚本用截取后的特征加噪生成训练输入。组合前要验证特征来源、提取方法、维度、时间步和 checkpoint 的契约。更换特征或 Adapter 时记为联合配置。[特征提取](https://github.com/szaaaaaa/MambaVoiceLab/blob/e49ee87/inference/asr/nemotron_streaming.py#L921) · [声学消融](https://github.com/szaaaaaa/MambaVoiceLab/blob/e49ee87/training/turn_adapter/run_experiments.py#L41)

## 3. 成熟 Benchmark 复用方案（A 为主，B 为辅）

### 3.1 ASCEND：真人中英混说 ASR

- 原始论文：[ASCEND: A Spontaneous Chinese-English Dataset for Code-switching in Multi-turn Conversation（LREC 2022）](https://aclanthology.org/2022.lrec-1.788/)
- 官方资源：[GitHub](https://github.com/HLTCHKUST/ASCEND)、[Hugging Face](https://huggingface.co/datasets/CAiRE/ASCEND)

ASCEND 包含约 10.62 小时、12,300 条自然对话语音，来自 23 名中英双语说话人，覆盖自然语言切换、犹豫和口语表达，并提供转录、说话人、会话、语言及主题等信息。

采用 MER（Mixed Error Rate，混合错误率）：每个汉字为一个评分单位，每个英文词为一个评分单位，对混合序列计算编辑距离。

$$
\mathrm{MER}=\frac{S+D+I}{N}
$$

其中 $S$ 为替换数，$D$ 为删除数，$I$ 为插入数，$N$ 为参考文本评分单位总数。

```text
参考文本：这个 encoder 的输出维度是多少
识别结果：这个 decoder 的输出维度是多少
参考序列：这 | 个 | encoder | 的 | 输 | 出 | 维 | 度 | 是 | 多 | 少
预测序列：这 | 个 | decoder | 的 | 输 | 出 | 维 | 度 | 是 | 多 | 少
```

MER 为 1/11 = 9.09%，但关键技术词错误可能导致 LLM 回答完全不同的问题，必须独立报告术语指标。

| 复用方式 | 内容 |
|---|---|
| 直接复用 | 真人混说音频、转录、官方划分、MER 评分原则 |
| 中文领域适配 | 简繁体、缩写、数字、版本号、模型名评分规则 |
| 项目补充 | ASR、TTS、Transformer、数据库、操作系统等自然技术对话 |
| 局限 | 香港双语说话人的语言习惯与目标用户有差异；普通混说不足以覆盖技术词 |

ASCEND 检验真人自然混说，合成技术语音定位指定术语错误。按官方划分、说话人和会话盘点可用样本，再定中文主导筛选规则和数量。先前探索用过部分 validation，纳入开发回归。官方 test 预留外部对照，启用前核查项目使用历史。项目的真人技术验收另行采集。

### 3.2 Full-Duplex-Bench：实时交互行为

- 原始论文：[v1.0（2025）](https://arxiv.org/abs/2503.04721)、[v1.5（2025）](https://arxiv.org/abs/2507.23159)
- 官方资源：[GitHub](https://github.com/DanielLin94144/Full-Duplex-Bench)、[项目主页](https://full-duplex-bench.github.io/)

v1.0 包含四类交互行为，共 727 个测试样本：

| 场景 | 原始样本数 | 评价内容 |
|---|---:|---|
| 真人句中停顿 | 216 | 停顿期间是否错误接管话轮 |
| 合成句中停顿 | 137 | 不同停顿场景下的等待能力 |
| 自然轮次交接 | 119 | 接话正确性、延迟 |
| 助手附和 | 55 | 附和频率与时机、是否抢话 |
| 用户主动打断 | 200 | 是否让出话轮、回应及延迟 |

v1.5 增加用户打断、用户附和、用户与他人交谈、背景人声四类重叠语音场景，共 499 个样本。

复用时间同步回放协议。v1.0 的文件随任务变化，v1.5 每例提供重叠输入、无重叠对照与事件窗口。生成的输出作为每次运行的产物保存。

```text
input.wav                 用户语音输入
clean_input.wav           v1.5 无重叠对照
pause.json                句中停顿标注
turn_taking.json          轮次交接标注
interrupt.json            打断标注
interrupt.wav             独立打断音频（部分场景）
transcription.json        带时间戳的转录
metadata.json             v1.5 重叠语音事件标注
output.wav                项目回放生成的系统输出
```

系统接收用户音频流，生成时间对齐的输出，再计算话轮接管率（TOR）、停止延迟、响应延迟及交互行为分类。具体文件布局按官方版本和场景适配。

| 复用方式 | 内容 |
|---|---|
| 直接复用 | 场景分类、事件标注和时间同步回放。满足官方接口与标注要求的原版子集可沿用原版评分脚本 |
| 中文适配 | 中文附和词、犹豫、打断意图、语义相关性评分、中文转录工具 |
| 项目测量 | VAD、ASR partial/final、EOT、取消指令、播放队列、声卡输出 |
| 局限 | 原版以英文为主；CANDOR 子集需要申请访问 |

首版优先使用静态回放体系；动态交互及工具调用扩展可作为后续补充。

当前已接入 v1.5 的主动打断、用户附和和对旁人说话各 5 例。开始时回放官方无重叠轨中的上文，等待 Pi 通过实际 TTS 播放，再注入官方标注的重叠窗口。两段输入共用同一个 Pi 会话及音频时间轴。对主动打断用例检查旧回复停播、新发言提交、新首音和已听前缀交接。结果采用 VoiceAgent 软件回放口径。音频归档来自[公开镜像](https://huggingface.co/datasets/zhaochenyang20/full-duplex-bench)，构建时核对三份归档的 SHA-256。

### 3.3 Seed-TTS-Eval：TTS 合成质量

- 原始论文：[Seed-TTS: A Family of High-Quality Versatile Speech Generation Models（2024）](https://arxiv.org/abs/2406.02430)
- 官方资源：[GitHub](https://github.com/BytedanceSpeech/seed-tts-eval)、[项目主页](https://bytedancespeech.github.io/seedtts_tech_report/)

常规测试集包含约 2,000 条中文及 1,000 条英文样本，另有中文困难样本。

| 指标 | 方法 |
|---|---|
| CER/WER | 固定 ASR 转录合成音频，与目标文本对比 |
| SIM | WavLM-large 提取说话人嵌入，计算参考与生成音频的余弦相似度 |

官方评分脚本使用 Paraformer-zh 评测中文、Whisper-large-v3 评测英文，并提供 `cal_wer.sh` 和 `cal_sim.sh`。

```text
样本ID | 参考文本 | 参考音频 | 目标文本 | 真实目标音频（可选）
```

| 复用方式 | 内容 |
|---|---|
| 直接复用 | `zh/meta.lst`、`zh/hardcase.lst`、参考音频协议、CER/SIM 脚本 |
| 中文技术适配 | MER、技术词发音、数字及符号朗读规则 |
| 项目补充 | LLM 长段解释、流式分句、标点停顿、首段可听延迟、卡顿 |
| 局限 | CER/SIM 不足以评判自然度、重音、语速、断句 |

**用固定的外部 ASR 评分。** 官方 Seed-TTS-Eval 及其 FunASR、ModelScope 等依赖在独立环境运行。评测结束后以 CLI 读取已保存音频和清单，记录评分器版本。改用 Sherpa-ONNX 或替代说话人编码器时记录项目口径，报告注明评分器版本。音色可对齐时才计算 SIM。

### 3.4 系统回归补充：HumDial-FDBench

- 原始论文：[Full-Duplex Interaction in Spoken Dialogue Systems: A Comprehensive Study from the ICASSP 2026 HumDial Challenge](https://arxiv.org/abs/2604.21406)
- 官方资源：[GitHub](https://github.com/ASLP-lab/HumDial-FDBench)

基于真人录制对话，覆盖中文及英文，并继承 Full-Duplex-Bench v1.5 的方法。场景涉及追问、否定、重复、切换主题、停止、用户附和、停顿及第三方说话。已从[官方固定版归档](https://huggingface.co/datasets/ASLP-lab/HumDial-FDBench/blob/ed1770a6265ffe9f0e5cd999290936ccab43482b/Humdial-Track2-Test.zip)提取 15 条普通话语音，停顿、停播和附和各 5 条。停顿保留原始句内间隔。停播和附和使用原始用户片段，与 VoiceAgent 自己的播放叠加，测试 Pi 的动作。时间锚点采用官方片段标注，报告将这批用例作为项目回归。15 个源编号组的说话人身份未经核实。

| 评测对象 | 优先来源 |
|---|---|
| 通用 ASR | 现有 430 条 |
| 真人中英混说 | ASCEND |
| 技术词 ASR | 现有 72 条合成语音 + 独立真人技术语音 |
| 中文轮次与打断 | HumDial-FDBench |
| 可控交互边界 | Full-Duplex-Bench 回放协议 |
| TTS 质量 | Seed-TTS-Eval + 自建技术文本 |
| 延迟与资源 | VoiceAgent 本地实测 |

### 3.5 Pipecat STT Benchmark：实时 ASR 统一测量

官方实现：[pipecat-ai/stt-benchmark](https://github.com/pipecat-ai/stt-benchmark)，[TTFS 测量说明](https://github.com/pipecat-ai/stt-benchmark/blob/main/docs/measuring-ttfs.md)，[官方评测页面](https://www.pipecat.ai/benchmarks/speech-to-text)。

复用相同输入管线、固定 VAD、转录成功率、TTFS（Time to Final Segment，用户语音结束至完整最终转录可用的延迟）和分位数统计；保留每条结果。英文语义 WER 不直接当中文 MER，中文混说采用 ASCEND 的混合单位评分，语义正确性作为独立补充。Pipecat 的 VAD 结束信号扣除 hangover 是估算锚点；本项目主指标使用标注/采集的真实语音结束，另报告 VAD 锚点版，不能混用。无需把 VoiceAgent 迁移到 Pipecat。

### 3.6 可选补充（按需接入）

- [Open TTS Leaderboard](https://github.com/huggingface/open-tts-leaderboard)：参考模型适配及批量运行方式；首版直接使用 Seed-TTS-Eval，不建设第二套 TTS runner。
- [TurnBench](https://turnbench.sesame.com/)：参考连续对话事件标注与判停/打断评价；若测试标注未公开，不将其作为本地有监督评分集。
- [DNS Challenge](https://github.com/microsoft/DNS-Challenge) 与 [AEC Challenge](https://github.com/microsoft/AEC-Challenge)：音频预处理/AEC 优化时参考配对干净语音、噪声/回声条件及评分；非当前 P0 数据采集要求。

所有官方复用先核验许可、数据可访问性、版本、脚本依赖；保留原版指标用于可比性，中文领域适配分开报告。无需引入多个上游框架，只实现数据及评分适配器。

## 4. 统一评测矩阵

| 模块 | 测试输入 | 预期行为 | 主指标 | 必须同时检查的副作用 |
|---|---|---|---|---|
| 音频预处理 / AEC | 原始干净语音、同源噪声/回声混合、实机双讲 | 去噪与回声同时保留用户人声 | 下游 MER 差值、双讲用户保留率、仅回声段 ERLE | 语音失真、弱音漏检、额外延迟、误打断 |
| VAD | 有时间标注的连续语音、静音、弱音和噪声 | 正确发现语音边界 | 漏检/误检、起止偏差、短语音召回 | ASR 截断、空闲解码、判停延迟 |
| ASR | 通用中文、ASCEND、技术词合成及真人语音 | 准确转录、保留英文术语、简体中文输出 | MER、CER、技术词准确率 | 通用识别退化、繁体输出、RTF、显存 |
| 流式 ASR | 按原始时间逐帧输入 | 尽早输出稳定 partial，最终完整转录 | Final MER、稳定前缀延迟 | 中间结果反复修改、漏字、提前输出错误意图 |
| TTS | Seed-TTS 中文与困难文本、技术词、长段技术解释 | 发音准确、音色一致、自然停顿 | 回转 MER/CER、术语发音正确率、盲听偏好 | SIM、TTFA、RTF、重复、漏读、卡顿 |
| 轮次判定 | 短问句、长句、完整陈述、语义未完成句 | 真正说完后及时接话 | EOT Recall、判停 P50/P95 | 错误截断、未接话、重复提交 |
| 句中停顿 | 真人犹豫、思考、可控静音 | 等待用户说完 | 误截断率、TOR | 真正说完后等待过久、错误启动 LLM |
| 用户主动打断 | 播报期间说停止、追问、纠正、切换话题 | 暂停或取消旧回复，处理新意图 | 打断成功率、实际可听停止 P50/P95 | 误打断、用户语音丢失、旧音频重播 |
| 用户附和 | 嗯、对、是的、明白了 | 保留回复，必要时避让后继续 | 附和误取消率 | 暂停时长、恢复延迟、错误新回复 |
| 助手主动附和 | 用户长时间表达 | 合适时机简短附和，不抢话 | 附和时机正确率、TOR | 打扰、过度附和、额外 ASR 触发 |
| 助手主动插话 | 关键歧义、影响后续判断的错误、转述和自行改口 | 适时澄清或提醒，必要时继续听 | [开口时机、提醒价值与让话](#助手在用户发言中开口) | 误纠错、抢话、用户重说 |
| 噪声与回声 | 咳嗽、键盘、第三方人声、自身播报 | 不触发虚假指令 | 误打断率、自触发率 | 打断召回下降、AEC 用户语音失真 |
| 推测生成 | 稳定 partial、句尾补充、否定、数字及术语修正 | 提前计算，确认前隔离候选 | 有效命中率、实际延迟收益 | 错误采纳、废弃 token、额外推理、错误工具调用 |
| 端到端延迟 | 相同音频、上下文、任务 | 快速输出正确有效回答 | 首个有效语音延迟 P50/P95 | 正确率、抢话、超时、填充词伪造低延迟 |
| 资源开销 | 固定负载、多轮、长时间运行 | 8 GB 显存环境稳定运行 | 峰值显存、内存、CPU/GPU、RTF | OOM、掉帧、音频欠载、延迟漂移、低质量回退 |

RTF（Real-Time Factor，实时率）为处理耗时除以音频时长；0.5 表示处理 10 秒音频需要 5 秒。TTFA（Time to First Audio）为 TTS 请求至首个音频块的时间。EOT（End of Turn）为话轮结束。

`evaluation/end_to_end/benchmark.py` 已列出 S07–S10 的目标。相关功能只有在用例实际运行并留下结果时，才能记为门禁通过。

每次修改只需运行对应的专项子集及固定系统回归子集，而非所有公开语料。完整组合筛选和最终验收再运行相关全量子集。

| 修改项 | 专项必跑 | 固定系统回归关注 |
|---|---|---|
| 预处理/VAD | 噪声、弱音、边界、ASR 降噪对照 | 话头丢失、误触发、抢话、可听延迟 |
| ASR | 通用、混说、技术词、流式 TTFS/RTF | 意图、判停、打断、响应延迟、同卡显存 |
| TTS/分句 | 中文质量、困难词、长文本、流式首包 | 首个有效语音、卡顿、打断残留、资源 |
| Turn Adapter | 固定特征或转录事件，EOT/停顿曲线 | 误截断、响应、重叠语音 |
| 打断与附和 | 固定事件控制器回放 | 真音频打断、恢复、已听前缀 |
| 推测生成 | partial/final 边界与开关对照 | 首个有效回答、错误采纳、额外 token |
| 推理引擎/精度 | 相同权重的精度与性能对照 | 同卡争用、OOM、卡顿、延迟尾部 |

## 5. 核心模块具体评测方法

### 5.1 音频预处理与 VAD

使用同一份 PCM 的干净、噪声、弱音和回声版本，按原始音频分组；人工/对齐标注语音区间和短指令。固定 ASR 与后续组件，比较预处理开关、重采样、VAD 阈值和 preroll 的影响。报告每小时误触发次数、语音事件漏检率、起止点偏差、前后截断长度、空闲解码次数与下游 MER。ERLE 仅在有独立回声参考且无近端发声的区间计算；双讲时另测目标用户语音保留。合成混音不能替代真实房间 AEC 验收。

### 5.2 ASR：技术词与真实混说

| 子集 | 回答的问题 |
|---|---|
| 通用中文 | 模型替换或微调后通用能力是否下降 |
| 真人中英混说 | 自然语言切换能否正确识别 |
| 合成技术语音 | 指定术语是否改进 |
| 真人技术语音 | 改进是否迁移到真实用户发音 |

先检查 24 个独立技术文本的覆盖范围，再补充缺口：

| 类型 | 示例 | 测试重点 |
|---|---|---|
| 单个英文词 | 这个 encoder 的输出维度是多少 | 基础切换 |
| 多英文词 | Transformer 的 attention 和 FFN 有什么区别 | 连续混说 |
| 缩写 | ASR、TTS、VAD、FFT、ONNX | 字母识别 |
| 相似词 | encoder / decoder；FP16 / BF16 | 概念区分 |
| 数值版本 | RTX 5070、CUDA 12.8、16 kHz | 数字单位 |
| 路径标识符 | `inference/server.py`、`forward` 函数 | 代码表达 |
| 自然口语 | 那个……encoder 的输出，呃，是多少维来着 | 犹豫、重复、自我修正 |
| 纠错 | 我刚才说的是 decoder，不是 encoder | 否定与最终意图 |

保留两套文本：

- **内容归一化评分**：统一英文大小写、全半角、无关标点和繁简体，使用预定义数字与缩写映射计算 MER/CER。
- **原始输出评分**：保留实际结果，统计繁体字、格式、拼写与标识符错误。

术语主指标为 **参考术语召回率、术语误报次数、无术语句的误报率**。参考记录每次出现及允许别名，按归一化文本和位置一对一匹配。同一句出现两次 `encoder`，识别一次只命中一次。预测中的额外词表项计误报。将 `encoder` 错写为 `decoder` 时，分别记一次漏报和一次误报。报告每个词的计数、配对修复及新增错误，并用 MER 统计整体替换、删除和插入。技术对话同时评估最终对象或意图。对于「别改 encoder，先查 decoder」，转写应保留两词，最终对象为 decoder。

术语词表、数字与别名规则在跑前冻结。路径和版本号用原文核对，另报归一化后的内容分。

流式附加指标包括首个非空 partial、稳定前缀、最终转录 TTFS、修订次数、解码调用数与累计解码输入时长。TTFS 以标注的语音尾点到最终转录可用为主，另报 VAD 估算版。缺少 final 时计失败，并随成功样本的延迟一起报告。专项评测先测固定语音边界，系统回放再使用实际 VAD 与判停。

### 5.3 TTS：可懂度、自然度和实时性

- **固定文本模式**：相同文本及参考音频，测模型质量与速度。
- **真实流式模式**：回放固定 LLM token 序列，固定文本、间隔和分句策略，测对话场景表现。

示例：

> Transformer 的 encoder 由多层 self-attention 和 feed-forward network 组成。假设 batch size 是 4，sequence length 是 128，hidden size 是 768，那么输出张量的形状就是 4、128、768。

评价英文发音、数字、术语、断句、首段播放速度及卡顿。客观评分使用固定外部 ASR，并抽样人工核对其错误；音色克隆额外计算 SIM，无共同目标音色时标记为不适用。

主观评分采用匿名、随机顺序 A/B 盲听，评价自然度、术语发音、断句节奏及整体偏好，允许选择无明显区别。若使用 MOS（Mean Opinion Score，平均主观评分），按固定 1–5 分量表独立评分。

首版 60 个独立目标文本，每个样本至少 3 名听者。听者与文本存在相关性，180 次评分不能视为 180 个独立文本。仅项目作者参与时，结论仅代表个人体验。

### 5.4 轮次判定与句中停顿

| 输入 | 预期 |
|---|---|
| 什么是 encoder？ | 接话 |
| 给我讲一下……（停顿 800 ms）encoder 的输出 | 等待 |
| 这个模型的……（停顿 1,200 ms）参数量是多少？ | 等待 |
| 我想知道 Transformer 的结构。（停顿） | 接话 |
| encoder 和 decoder……嗯……它们有什么区别？ | 等待 |

| 可控停顿长度 | 作用 |
|---|---|
| 200–400 ms | 普通短停顿 |
| 400–700 ms | 常见阈值附近 |
| 700–1,200 ms | 思考、犹豫 |
| 1,200–2,000 ms | 长时间思考 |
| 2,000 ms 以上 | 压力测试 |

当前阈值为 $T$ 时增加 $T-100$、$T-50$、$T+50$、$T+100$ ms 的边界测试。标注实际句中停顿窗口与最终结束时刻，不能仅依据静音长短认定话轮结束。

$$
\mathrm{FCR}=\frac{\text{发生错误提交的句中停顿事件数}}{\text{句中停顿事件总数}}
$$

分别记录内部误判、错误提交、实际可听抢话次数。推测计算允许提前启动，正式提交与播放必须符合轮次判定。

$$
L_{EOT}=t_{commit}-t_{speech\_end}
$$

$t_{speech\_end}$ 为人工标注的真实话轮结束时刻，$t_{commit}$ 为正式提交时刻。使用同组样本绘制判停延迟—误截断率曲线，寻找合理工作点。

Pi 报告的 `interaction` 按尾点来源分别统计。每个应答事件至多匹配一次尾音后的正式提交，提前提交、重复提交及无需应答时的提交均计为误触发。打断与附和指标只纳入确认了旧回复播报重叠的用例。软件打断成功还须观察到旧回复停声并通过该用例的行为断言。第三方人声和附和的误取消分别计数。缺少可评事件时，该项比例留空。已有逐例报告可用比较命令复算。

### 5.5 主动打断与附和

```mermaid
flowchart TD
 A["t0：用户开始说话"] --> B["t1：检测用户人声"]
 B --> C["t2：避让或暂停指令"]
 B --> D["t3：确认打断意图"]
 D --> E["t4：取消指令发出"]
 E --> F["t5：播放模块收到取消"]
 F --> G["t6：旧回复最后可听音频"]
 D --> H["t7：用户打断语句结束"]
 H --> I["t8：新回复有效播放"]
```

事件可能并行，必须记录真实时间戳。

| 指标 | 计算 | 定位 |
|---|---|---|
| 人声检测延迟 | t1 − t0 | VAD、采集 |
| 避让指令延迟 | t2 − t0 | 打断预判、调度 |
| 打断确认延迟 | t3 − t0 | ASR、意图分类、Turn Adapter |
| 取消传输延迟 | t5 − t4 | Runtime、WebSocket、线程 |
| **实际可听停止延迟** | **t6 − t0** | 用户还要听多久旧回复 |
| 取消后的残留 | max(0, t6 − t5) | 播放队列及设备缓冲 |
| 打断后新响应延迟 | t8 − t7 | 新一轮处理效率 |

旧回复可能在确认前已暂停，故 t6 可早于 t5；必须确认旧音频此后未恢复。若无新回复是预期行为（如要求停止），t8 不适用。

| 插话 | 预期行为 |
|---|---|
| 嗯；嗯，你继续；对 | 继续原回复 |
| 嗯，等一下 | 暂停或取消，等待 |
| 不对，我问的是 encoder | 停旧回复、处理纠正 |
| 停 | 停止输出、保持安静 |
| 继续讲 | 恢复相关内容 |
| 什么意思？ | 停止播报、回答追问 |
| 咳嗽或键盘 | 不正式取消 |
| 第三方人声 | 忽略非目标用户指令 |

完整打断成功要求旧回复停止、无过期音频重播、用户新语音不丢失、后续行为符合意图。仅收到 cancel 不算成功。

硬件阶段用 WASAPI Loopback 记录系统音频端点，并与日志对齐。外接麦克风、耳机耦合或电气回环用于测实际设备输出，能覆盖声卡或蓝牙缓冲。输出端点、物理输出和取消指令使用独立字段。预先固定输出判静音规则与旧音频观察窗口。

#### 助手在用户发言中开口

以下为[自然交流工程方案](engineering/LISTENER_TIMING.md)的拟测项。上文 t0–t8 衡量用户打断助手（Barge-in）。按话轮交接（Turn-taking）分别标注用户继续持有话轮、助手请求接话和用户已交出话轮。助手在停顿处开口和在连续人声中插话分组计数，不能用前者推算后者的成功率。这里从用户仍持有话轮时开始观察，分别评价附和、情绪回应、澄清和纠错。保留安静倾听、轮末作答的对照。

| 关注点 | 统计方法 |
| --- | --- |
| 时机与覆盖 | 以实际可听首音匹配允许该动作的时间窗，一次开口和一个机会最多各匹配一次。匹配数除以开口数为适时率，除以标注的可开口机会数为覆盖率。允许沉默的机会单列，未覆盖不直接判错 |
| 打扰与让话 | 统计有助手声音侵入的禁说区间数及总区间数，另记重复开口。用户恢复讲话且助手仍在发声时，测量从用户起音到助手有效停声的时长，报告 P50/P95、未停次数和重播次数 |
| 提醒的价值 | 按继续推算、引用、自行修正等分组，分别报告内容错误、内容正确却不合时宜、有用提醒和错过必要提醒的次数与分母。用真人对话核实重说、返工和完成时间 |
| 主观感受 | 同段随机配对，按自然度、被倾听感、打扰感分别报两侧偏好、无差别、两侧均打扰和有效人数。单列分歧与反例 |
| 原有问答 | 复核提前提交、漏听、误取消、回声自触发、漏答和正式回答首个有效语音 P50/P95。助手短反馈单独计时 |

建议开口、合成首包和用户实际听到的时刻分开记。只记录建议时只报候选匹配，不推算实听表现。分母为零时填未测。保留逐例结果和相对原问答路径的变化，避免仅以更高的开口频率判断改善。

### 5.6 推测生成

当前默认关闭推测生成。桌面编排器实例化了 `SpeculativeGenerationController`，Pi 主会话是否执行相同路径须独立验证。首版保留已有控制器检查，确认真实路径执行后再测系统收益。`tokenOverlapSimilarity` 以空格切分词，中文词序及否定样例应单独覆盖。

`evaluation/end_to_end/speculative_replay.ts` 用 `speculative_cases.tsv` 中 60 个固定文本对运行现有控制器，检查启动、采纳、废弃及缓冲状态。保留首批 10 例，并增加语义等价、数字或型号变化、否定、意图变化、顺序对调及未达到启动条件的用例。桌面路径能创建候选，未调用最终文本确认或草稿增量缓存接口。Pi 主会话也未接入。首音收益、实际请求数和 token 浪费率缺少可运行的系统路径。

| Partial | Final | 预期 |
|---|---|---|
| 讲一下 encoder | 讲一下 encoder | 确认候选 |
| 讲一下 encoder | 讲一下 encoder 的作用 | 验证候选能否满足完整请求 |
| 讲一下 encoder | 讲一下 decoder | 废弃 |
| 介绍 ASR 和 TTS | 介绍 ASR，不要介绍 TTS | 废弃 |
| RTX 5070 | RTX 5090 | 废弃不适用候选 |
| 删除这个文件 | 不要删除这个文件 | 禁止错误提交或执行 |

$$
\mathrm{HitRate}=\frac{\text{正确采纳候选数}}{\text{启动候选总数}}
$$

$$
\mathrm{WasteRate}=\frac{\text{被废弃候选生成 token 数}}{\text{全部推测生成 token 数}}
$$

核心指标为同一输入下开关推测生成的首个有效语音延迟差。另报告每轮额外 LLM 请求、额外 token、显存、GPU 占用、错误采纳率、错误推测导致的二次生成延迟。

未确认内容提前播放、污染历史或执行外部工具均为严重错误，发现一次即不通过验收。涉及工具的测试采用隔离 Mock，避免真实副作用。

## 6. 候选筛选与组合实验

### 6.1 三阶段筛选

1. **组件筛选。** 固定输入和接口。从已接入的 Whisper base、Whisper Turbo、SenseVoice、Qwen3-ASR 中先选一个明确的 A/B。TTS 先比较已接入的 Melo 与 Qwen3。TensorRT 属于独立候选，须先通过合成和流式接口测试。
2. **System：单组件替换。** 将每个候选分别替换到同一冻结基线中，在固定系统集上验证真实收益与代价。组件独立测试可固定参考输入，但系统测试中保留该组件带来的真实下游变化。
3. **组合试验。** 固定 EOT，先比较两套 ASR 和两套 TTS 的 2×2 组合。只有兼容的系统配置进入试验，最终候选冻结后跑独立验收。

### 6.2 组合设计与兼容性

兼容矩阵记录 ASR 特征提取方式、维度、层选择、时间步，以及 TurnGRU checkpoint 与校准版本。配套切换或重训 Adapter 时，记作 ASR + Adapter 联合配置，再通过固定其他因子的对照归因。

| 因子 | 例子 | 控制方法 |
|---|---|---|
| ASR | A1 / A2 | 同 PCM、同文本评分器、同解码策略级别；记录功能差异 |
| TTS | T1 / T2 | 同目标文本、分句、播放参数；共同参考音色可用时才比 SIM |
| EOT | E1 / E2 / E3 | 同标注、同策略接入路径；依赖真实 ASR 特征 |
| 固定项 | VAD、LLM、AEC、Pi、采样率、设备 | 锁定配置及 backend，除非该因子正被测试 |

组合使用同一固定系统回归集和相同的样本顺序，独立进程成对交错运行。第一轮 2×2 已能提供可解释结果后，可考虑增设 EOT 策略或使用有计划的部分因子设计。

以两种 ASR 和两种 TTS 为例，EOT 固定时，ASR 的收益在两种 TTS 下分别为 `M(A2,T1)-M(A1,T1)` 与 `M(A2,T2)-M(A1,T2)`；两者之差反映 ASR×TTS 的交互影响。若 A2 独立更快而同卡 A2+T2 更慢，应保留此反例并检查显存、GPU 调度和队列，而非归咎于单一模型。

### 6.3 先门禁，再 Pareto，最后盲听

功能不可用、静默回退、过期音频重播或超过设备硬预算的配置淘汰。系统显存预算保留显示和其他进程余量，由本机观测校准。只超过单项相对延迟或显存目标的候选可以参加限额组合试验，最终组合仍须达到预先冻结的发布门槛。

在通过门禁的候选中，使用 Pareto Frontier（帕累托前沿）：若 A 在所有目标上不劣于 B，并且至少一个目标更好，则 A 支配 B。正式筛选需考虑置信区间和等效界限；统计上不确定的差异不能据点估计草率淘汰。

下表为虚构筛选示例（假设其他门禁均通过）：

| 组合 | 真人混说 MER ↓ | 有效语音 P50 ↓ | TTS MOS ↑ | 同卡峰值显存 ↓ |
|---|---:|---:|---:|---:|
| A | 8% | 1,200 ms | 4.3 | 6.5 GB |
| B | 9% | 650 ms | 4.1 | 4.2 GB |
| C | 12% | 900 ms | 3.8 | 5.1 GB |
| D | 7% | 1,500 ms | 4.5 | 7.2 GB |

若差异可信，C 被 B 支配；A/B/D 分别代表均衡、快速、高质量候选。针对中文技术问答的最终选择，优先关键意图及术语正确、可自然打断、响应流畅，再在可接受质量范围内减少延迟和资源。具体偏好通过同任务盲听/盲测确定，不预设任意加权总分。

### 6.4 配置冻结与实验节奏

- 当前正式基线保持不变；探索性候选与现行基线配对。每接受一次修改，记录新的 baseline ID，同时保留初始基线以观察累计收益。
- 在开发回归上筛选及比较组合。晋级要求遵循第 6.3 节。独立验收只运行预先冻结的候选，结果用于通过或拒绝该次发布。
- 单组件更换可同时改变其必要的适配器，但必须记录配置 diff；若其他算法/参数也被改动，标为联合实验，并安排后续消融归因。

## 7. 数据采集与代表性

### 7.1 已评测的 502 条音频

| 来源 | 音频数 | 用途 |
|---|---:|---|
| 通用 Qwen3-TTS | 300 | 100 个文本 × 3 个音色。通用合成回归 |
| AISHELL-1 | 50 | 普通话朗读 CER |
| WenetSpeech TEST_NET | 50 | 真人网络语音 CER |
| LibriSpeech test-clean | 30 | 纯英语 WER |
| 技术词 Qwen3-TTS | 72 | 24 个文本 × 3 个音色。指定术语定位，按原句分组 |

已有 430 条跑过 Whisper base、Whisper Turbo、SenseVoice 和 Qwen3-ASR。另 72 条有 Whisper base 和 Qwen3-ASR 报告。502 条全部纳入工程回归，验收另备。保留每个来源、语言和样本类型的分数。同一文本的三种音色算作一组。合成源与被测 ASR 的关系作为待检验因素。若要判断合成语音上的收益能否迁移，在真人技术请求上复测；若要估计合成源影响，补同文本的真人与合成配对。[公开集报告](https://github.com/szaaaaaa/MambaVoiceLab/blob/e49ee87/docs/experiments/2026-12-02-public-asr-benchmark.md) · [技术集报告](https://github.com/szaaaaaa/MambaVoiceLab/blob/e49ee87/docs/experiments/2026-12-03-technical-voice-benchmark.md)

### 7.2 专项评测样本预算（逐步建设）

下表是扩样预算。P0 先冻结 502 条，录制 20–30 个真人技术表达作为标注和评分试点，并建小型系统回归。真人试点用于校准；正式验收在候选冻结后使用预留分组。公开子集数量以满足条件的说话人、会话和许可为准。

| 测试集 | 日常回归 | 独立验收首批 | 来源 |
|---|---:|---:|---|
| 通用 ASR | 430 条 | 由试点方差决定 | 既有集做回归，独立部分用未参与项目选型与调参的公开分组或新录音 |
| 合成技术词 ASR | 72 条 / 24 文本 | 不承担独立验收 | 已有合成语音 |
| 真人中英混说 | 约 100 条 | 约 200 条 | ASCEND 中文主导混说，沿用官方划分并核查说话人和会话 |
| 真人技术对话 | 60 条 | 60 条 | 独立文本与说话人 |
| 常规中文 TTS | 60 条 | 120 条 | Seed-TTS-Eval |
| 困难中文 TTS | 30 条 | 60 条 | Seed-TTS-Eval hardcase |
| 技术解释 TTS | 40 文本 | 60 文本 | 真实技术回答与设计文本 |
| 正常话轮结束 | 60 事件 | 100 事件 | HumDial 或真人语音 |
| 句中停顿 | 60 事件 | 100 事件 | HumDial + 可控停顿 |
| 主动打断 | 60 事件 | 100 事件 | HumDial + 中文技术场景 |
| 用户附和 | 60 事件 | 100 事件 | HumDial + 项目场景 |
| 噪声、回声、第三方 | 60 事件 | 100 事件 | 公开数据、混音、实测 |
| 推测生成 | 60 事件 | 100 事件 | 固定 partial/final |
| 多轮端到端 | 12 会话 | 20 会话 | 每会话约 5 轮 |
| 长期稳定性 | 10 分钟冒烟 | 3 次独立 30 分钟 | 本地设备 |

同一音频可跨模块复用，但保持集合归属一致，不能重复计入独立样本总数。如果 ASCEND 官方未见样本不足，优先保留独立验收，缩小日常集。

### 7.3 自建数据的必要范围

**真人中文技术对话。** P0 先录 20–30 个自然表达校准任务卡，覆盖术语、无英文中文句、版本号与自我纠正。扩到约 120 个表达时，可从 6–8 名说话人起步，预先分配回归和验收任务。个人场景按日期、会话与任务留出；跨用户验收留出说话人。标注实际说出的内容和最终对象。以下任务卡示例要求询问模型输出维度。

> 这个 encoder 最后出来的是多少维啊？
>
> 我想知道 encoder 输出的 hidden size 是多少。
>
> 那个 encoder 的输出 shape 能给我解释一下吗？

录制试点可用以下任务，每项录两种自然表达。每个表达独立录制并按实际发音转写。预留验收时换会话和任务卡，跨用户验收也换说话人。

| 任务 | 标注重点 |
|---|---|
| 问 encoder 的输出维度，再问 decoder | 相近术语与最终对象 |
| 纠正助手对 Transformer 和 attention 的混淆 | 同句多术语及纠正对象 |
| 问 database 连接池如何排查，再用纯中文问同一意图 | 混说与无术语误报对照 |
| 报告 CUDA 版本和显卡型号 | 字母、版本与数字 |
| 口述一个代码路径和对应函数名 | 标识符保留 |
| 描述日志中一条 WebSocket 或 JSON 异常 | 缩写、自然语速 |
| 先说错端口，再改口报正确数字 | 原文数字和最终意图 |
| 问变量含义，中途思考再说完 | 句中停顿与尾音 |
| 在解释中请求助手暂停，再纠正要查的组件 | 插话起点、纯停令及继续处理 |
| 只用「嗯，你继续」或自然同义表达表示附和 | 听者附和及保持旧回复 |

**技术实时互动：** 少量双通道录音覆盖讲解中打断、追问、纠正、附和与思考。剩余边界测试利用插入静音、叠加音频。

**真实设备行为：** 测量耳机或扬声器播放、麦克风采集、缓冲残留、AEC、自触发及 GPU 负载。

#### 个人语料采集

双击录音启动脚本，或在仓库根目录运行下方第一行。请选择用途、麦克风和稳定的匿名说话人 ID。每次打开程序、切换用途或点击「新会话」时生成新的会话 ID。同一内容的改写用同一文本组，换用途后录新的表达。

自采录音、校对标注和导出快照默认保存在 `data/recordings/personal-asr/`。其他录制项目可通过 `--root` 指定 `data/recordings/` 下的目录。实际路径显示在窗口底部。确认采用的评测快照将 WAV 和 `manifest.jsonl` 一起存放到 `data/eval_sets/` 中对应模块的目录。[数据存储规则](VoiceAgent_PRD.md#41-数据存储与防泄漏硬约束)

1. 点击「开始录音」，说完后点「停止录音」。每次最长约 60 秒，停止后原始单声道 PCM16 WAV 会立即保存到当前数据目录的 `<用途>/audio/`。
2. 回听波形上的录音，填写实际说出的文字。若本机 VoiceAgent 后端已在 `127.0.0.1:8765` 运行，可点击「本地 ASR 生成初稿」再修改。技术词可按出现顺序填写，重复出现也重复填写。
3. 在波形上点击语音首尾位置并分别设为起点和尾点，或直接填写毫秒数。试听标注段后点击「确认校对并保存」。左栏可重新打开原始录音，撤回校对可将样本移出后续导出。
4. 点击「导出已校对样本」，从当前用途生成独立快照，包含 `manifest.jsonl` 和 16 kHz 单声道 PCM16 WAV。程序会复制导出目录。训练与验证清单记录 `audio`、`reference`、原始哈希及会话和文本组，可作为微调数据准备的输入。具体模型所需的标签和长度由训练侧生成。

选择「回归评测」录制的语料，可以传给 ASR A/B。示例中第二行读取已归档到 `data/eval_sets/asr/personal-regression` 的评测快照。

2026-12-06 的自建直录快照包含同一说话人、8 个会话的 100 条已校对录音，其中 74 条中英混说用于 MER，26 条纯中文用于 CER。该批仅用于评测，原始的 `train-20261206-185305-395781` 导出也从本轮训练和选模清单中排除。当前会话数可用于观察差值，低于生成配对置信区间的 10 组下限。

```powershell
& .\scripts\record-dataset.cmd
& .\.venv\Scripts\python.exe -m evaluation.runner --mode component --suite asr --baseline sensevoice --candidate x_asr --corpus 'data/eval_sets/asr/personal-regression' --out 'outputs/personal-asr-ab'
```

回归清单也可传给 Pi 软件回放的 `--reviewed`。界面采集的是普通发言，有句中停顿设计、播放重叠或多轮上下文的用例继续使用下方任务表。封存评测请遵循同一手册的清单审计和锁定流程。

#### 按任务表录制

`evaluation.end_to_end.import_recordings kit` 生成 24 个录制任务和对应的 TSV。录制每条任务的自然表达，把原始音频放入 `audio/`，用音频编辑器标记真实起点和尾点。`annotations.tsv` 的边界使用毫秒，句中停顿另填 `pause_start_ms` 和 `pause_end_ms`。`reference` 填实际说出的原文，`reviewed` 填 `yes`。每个收音会话填写稳定的 `speaker_id` 和 `session_id`。多声道文件使用从 0 开始的 `channel` 字段明确选择近端声道。导入会输出带原始文件 SHA-256 和人工复核锚点的 16 kHz 单声道 PCM16 清单。模板的任务属于回归，正式验收另用封存的任务与会话。

有 `context_audio` 文件名的任务要另录能触发一段较长回答的开场问题，在 `context_reference` 填问题原文，多声道时填 `context_channel`。回放先让 Pi 回答开场问题，再播放单独录制的打断或附和。连续会话按 `turn_index` 编号，重叠用例由前一轮提供待播音频。

正式真人技术录制任务生成到 `data/recordings/technical-acceptance/`，共有 60 张任务卡。24 条正常问答、12 条句中停顿、8 条打断后接话、8 条纯停止、8 条附和。表格已标为 `acceptance`，说话人和会话按实际录制填写。个人验收另选日期和会话，跨说话人验收另约未参与试点的说话人。任务卡只供录制，调参继续用 24 条试点任务。

连续会话任务生成到 `data/recordings/conversation-acceptance/`，共 20 组，每组五轮。表格已排好 `session_id` 和 `turn_index`，一位说话人记录一组的全部五轮。把每轮用户声道独立保存到卡片指定文件，再按试点规则填写转写和尾点。打断和附和使用前一轮助手的播放作为上下文，无需再填单独的 `context_audio`。

```powershell
& $py -m evaluation.end_to_end.import_recordings kit --out 'data/recordings/pilot'
& $py -m evaluation.end_to_end.import_recordings kit --suite technical-acceptance --out 'data/recordings/technical-acceptance'
& $py -m evaluation.end_to_end.import_recordings kit --suite conversation-acceptance --out 'data/recordings/conversation-acceptance'
& $py -m evaluation.end_to_end.import_recordings import --annotations 'data/recordings/pilot/annotations.tsv' --out 'data/eval_sets/system/recorded-pilot'
```

导入只在全部录音和标注通过校验后发布结果目录。补齐遗漏的 WAV 或标注后，可用相同的输出路径重试。已成功导入的目录保留原样。

| 样本层 | 目的 |
|---|---|
| 典型场景 | 代表日常技术交流 |
| 压力测试 | 术语密集、长停顿、强噪声、回声 |
| 历史 Bad Case | 防止已修复问题复现 |

没有真实使用日志时，各场景实际频率未知。分层报告，不将简单平均值宣称为日常总体错误率。

### 7.4 固定 System 回归集（首版轻量配置）

系统候选共用同一输入清单，按原音频或会话分组，固定 ID、任务、预期行为与插话触发规则。优先从回归数据与公开中文语音中取样，缺失场景补录。

| 场景 | 首批案例数 | 来源和主要断言 |
|---|---:|---|
| 中文技术短问/长问 | 20 | 现有技术语音、ASCEND、自采；术语、意图、有效首音频 |
| 正常结束及句中停顿 | 20 | 各 10；真人停顿与阈值边界、等待/接话 |
| 播报期主动打断 | 12 | 短命令、纠正、追问；停止、无重播 |
| 播报期附和 | 8 | 保留回复、可恢复 |
| 弱音、噪声、回声 | 10 | 耳机/外放独立记录；误触发与真打断 |
| 多轮恢复 | 5 会话（每会话 3–5 轮） | 已听前缀、纠正及继续，固定简单任务 |
| 历史 Bad Case | 7 个现有 B12/B13 例子 | 空闲污染、弱音、同音词、停顿等；可与上面重叠 |

完整工程回归目标约 70 个单场景加 5 个会话。首批从中选 15–20 例，覆盖问答、正常结束、句中停顿、打断和附和，历史 7 例可与其他类别重叠。逐场景报告失败数和分母。只有 8 个独立附和样本时，即使零误取消，绝对误取消率的单侧 95% 上界仍约为 31%。正式验收按关键指标的配对方差与分组数重新估计规模。

当前晋级集已固定 70 个单场景。20 条项目技术语音来自 20 个不同的文本，按发声长度各分 10 条（2.05–3.07 秒与 3.24–5.04 秒）。10 条正常结束采用 ASCEND 验证分片的真人混说。HumDial 贡献 10 条句中停顿、6 条纯停令、6 条打断后追问和 8 条附和。后面三个场景先回放同一录音中的开场问题，再在 Pi 播报时回放后续用户语音。剩余 10 条包含 3 条弱音、3 条加噪语音和 4 条纯噪声。数字回声和物理设备回环按专用协议另测。12 个多轮会话和 15 个默认冒烟用例都有独立入口。

同一说话人、来源会话或原始录音在配对区间中保持同组。ASCEND 和项目技术长短问使用能量代理尾点，HumDial 使用上游语音端点，其停顿范围由原录音的能量空档推定。ASCEND 官方测试分片保留为独立描述性对照。

## 8. 回归集与独立验收集

| 集合 | 使用时机 | 允许调参 |
|---|---|---|
| Smoke Set | 每次代码修改，基本功能检查 | 是 |
| Regression Set | 模型替换、参数修改、算法优化 | 是 |
| Acceptance Set | 候选版本冻结后的正式验证 | 否 |

现有 502 条已参与模型比较，全量归入回归。独立验收从新录或项目未用过的来源分组构建。验收后若据结果继续调参，这批数据转为回归，下次另用封存分组。

### 8.1 防止数据泄漏

| 字段 | 用途 |
|---|---|
| `sample_id` | 唯一样本 ID |
| `text_group_id` | 同一原句及高度相似改写的分组 |
| `speaker_id` | 说话人 |
| `session_id` | 原始会话 |
| `parent_audio_id` | 原始音频 |
| `augmentation_id` | 噪声、变速、停顿等增强版本 |
| `source_dataset` | 来源及版本 |
| `split` | 所属集合 |

```text
text_001
├── voice_A
├── voice_B
├── voice_C
├── voice_A_noise
└── voice_A_slow

以上五条必须属于同一集合。
```

真人语料按实际目标做说话人、会话和任务族隔离，交叉关联的样本按完整分组切分。同一句换音色或插入五种停顿仍跟随原句。已知固定合成音色可作为测试条件，重采样单位按原句计算。

独立验收还需检查与训练集、验证集、热词表构建样本重合的情况。公开模型预训练数据不可完全获知，只能保证项目自身未引入额外泄漏，不能证明模型从未见过公开 Benchmark。

`evaluation.acceptance` 接收带人工尾点的留出清单和一份或多份已使用语料清单，核对文件哈希、归一化文本、任务组、源音频和会话 ID。`cross-speaker` 同时核对已登记说话人，系统评分按说话人分组。`personal-session` 允许同一人另录的独立会话，系统评分按会话分组。已用清单也同时用于登记训练、验证和热词来源。漏填的来源和近义改写需要人工核对。工程回归可显式传入 `--cluster-by speaker_id`、`session_id` 或 `text_group_id`。缺少所选组 ID 的样本保留在点估计和计数中，该指标的区间置空。

验收锁保存代码、数据清单和政策的 SHA-256，以及冻结的两套模型配置。运行正式时延或行为判定前通过 `--acceptance-lock` 验证这些信息，结束后再次校验。模型权重与运行配置仍由各次报告记录。命令中的路径对应本地准备完成的清单。

```powershell
& $py -m evaluation.acceptance --reviewed 'data/eval_sets/system/acceptance/manifest.jsonl' --used 'data/eval_sets/system/regression/manifest.jsonl' --policy 'outputs/acceptance/policy.json' --baseline whisper_turbo:melo --candidate qwen3_asr:melo --mode cross-speaker --out 'outputs/acceptance/lock.json'
& $py -m evaluation.runner --mode system --suite core --split acceptance --reviewed 'data/eval_sets/system/acceptance/manifest.jsonl' --timing-policy 'outputs/acceptance/policy.json' --acceptance-lock 'outputs/acceptance/lock.json' --baseline whisper_turbo:melo --candidate qwen3_asr:melo --out 'data/eval_sets/system/runs/acceptance-result'
```

## 9. 可重复运行的回放协议

### 9.1 执行入口与系统回放边界

沿用 `evaluation/asr/` 和现有组件评测入口。`evaluation.runner` 已支持 ASR、TTS 专项对比、Pi 软件回放与 2×2 组合。各模式的执行命令见第 13 节。

- `component` 使用固定接口输入。离线 ASR 使用现有生产推理入口；仅经过 Python WebSocket 的回放按语音内核结果报告。
- `system` 和 `combination` 由 Python 启动真实 Python WebSocket 服务和轻量 Node/TS 回放，实例化生产 `PiVoiceSessionController`，复用既有 Pi 测试宿主及固定 token 流。PCM 经真实服务输入，控制器订阅服务事件并发送生产 TTS 与取消指令，覆盖分句、文本回声保护、纯停令、停播锁和恢复。
- 两个进程以共同的回放 ID 和音频采样点关联事件。每个用例启动前用五次往返校准单调时钟，选往返最短的一次估算偏移，记录时钟误差上界及音频注入的最大抖动。硬件回环和真实 Pi 模型会话使用各自的测量口径。
- Seed-TTS-Eval 的外部评分器只读保存后的音频，在单独环境和计时阶段运行。

### 9.2 统一样本格式

兼容 Full-Duplex-Bench 事件标注，并继承 ASCEND 来源及说话人字段。示例 JSONL 记录（排版后展示）：

```json
{
  "sample_id": "turn_pause_001",
  "text_group_id": "tech_encoder_001",
  "speaker_id": "speaker_03",
  "session_id": "session_012",
  "split": "regression",
  "source": "custom_real_speech",
  "audio": "audio/turn_pause_001.wav",
  "sha256": "<audio SHA-256>",
  "reference": "这个 encoder 的输出维度是多少",
  "language": "zh-en",
  "sample_rate": 16000,
  "action": "wait_then_respond",
  "speech_start_sample": 1600,
  "speech_end_sample": 61600,
  "speech_end_annotation": "human_reviewed",
  "events": [
    {
      "type": "mid_utterance_pause",
      "start_ms": 1200,
      "end_ms": 2100,
      "expected_action": "wait"
    },
    {
      "type": "end_of_turn",
      "time_ms": 3850,
      "expected_action": "respond"
    }
  ],
  "tags": ["technical", "code_switching", "hesitation"]
}
```

时间与 ID 均为示例。延迟子集冻结重采样后的 `speech_end_sample`，可用离线对齐或能量阈值初标，经人工复核后使用。测试输入保留原音频尾段。记录 `final_ready`、`commit`、软件输出首音与最终音频端点；硬件实测另记物理输出。缺少可信尾点标为不适用。双通道交互额外保存用户声道、助手参考、插话起点及触发规则。执行时每条记录写为一行 JSONL。

按[数据存放规范](../../data/README.md)保存完整清单、标注与音频。Git 保存脱敏的复现规则、版本、清单哈希和结论索引，逐例报告按[实验规范](research/EXPERIMENT_PROTOCOL.md#文件保存与复算)保存在本机。Manifest 记录源版本、SHA-256、重采样和增强参数。正式回放只读冻结音频，素材下载和生成均在计时前完成。

### 9.3 四种回放方式（与三种评测范围正交）

| 模式 | 输入方式 | 场景 |
|---|---|---|
| Offline | 完整音频或文本 | ASR/TTS 准确率及离线效率 |
| Fast Replay | 连续 PCM 帧，虚拟音频时钟，不做墙钟节流 | 确定性逻辑、历史 Bad Case、解码次数；不报告可听延迟 |
| Streaming Replay | 按真实时间逐帧发送 | 流式 ASR、EOT、打断、推测、系统延迟 |
| Hardware Loopback | 实际音频播放与采集设备 | 可听延迟、残留播放、回声、自触发 |

Streaming Replay 按采样点及单调时钟逐帧送入，记录实际发送时间与目标时间的差。用冻结语音尾点分别计算 TTFS 和 EOT 等延迟。失败、超时、提前响应单列。

打断使用两种触发模式：

- **固定时间触发**：同一时间点注入打断，复现特定运行时故障。
- **播放事件触发**。在相同回复片段的预定播放位置注入打断。换 TTS 时优先使用可比较的句段边界，记录实际触发位置。专项打断测试可固定同一助手参考音频。

规定时间内未播报的版本记录响应失败，不能排除后只统计成功案例。

### 9.4 同输入、同设备的新旧版本配对比较

单组件实验只改变一个组件，其余条件固定。组合实验按第 6 节记录联合变化。

| 实验 | 唯一改变项 | 固定条件 |
|---|---|---|
| ASR 替换 | ASR Checkpoint | VAD、Turn Adapter、LLM、TTS、音频。另核验 TurnGRU 最终收到的特征；若切换 Adapter 则标为联合实验 |
| EOT 优化 | 判停阈值或算法 | ASR 输出、LLM、TTS、硬件 |
| TTS 替换 | TTS Checkpoint | 文本、参考音频、分句 |
| 推测生成 | 开关 | ASR partial、LLM 参数、输入 |
| 推理加速 | 精度、引擎或单项优化 | 权重、输入、采样参数 |

组件级隔离后再运行端到端。例如 ASR 改变可能使 Turn Adapter 接收不同编码器特征，该下游影响属于真实代价，端到端测试应保留。

固定 RTX 5070 Laptop 8 GB，记录 Windows/WSL、CUDA、GPU 功耗模式、精度、随机种子、音频设备、缓冲区、网络及服务配置。

不同模型使用独立进程整轮交替，顺序可用 A→B、B→A。每轮同一套热机和用例顺序，冷启动单独报告。重复轮数依据试点的延迟波动决定。

固定 token 流用于测语音链路与控制器。测试识别收益时，另根据实际提交的内容判断意图及最终对象，或按预先定义的映射给出固定回复。真实 Pi 对话用于独立复核用户体验，记录外部服务版本及时间。

### 9.5 端到端延迟与资源拆解

```mermaid
flowchart TD
 A["用户真实发声结束"] --> B["ASR Final / EOT 提交"]
 B --> C["LLM 首个有效 Token"]
 C --> D["TTS 首个可合成文本段"]
 D --> E["TTS 首个音频块"]
 E --> F["播放队列"]
 F --> G["用户听到首个有效回答"]
```

部分阶段可以并行，记录绝对时间戳及关键路径，不能简单相加所有计算耗时。

$$
L_{E2E}=t_{first\_meaningful\_audio}-t_{user\_end}
$$

同时报告首个任意音频和首个有效回答延迟。播放“嗯”“好的”“我想一下”后才输出实质内容，不算实质响应已经开始。提前抢话、错误响应和超时单独计数；成功样本的延迟分布与失败率一起报告。

资源层同时记录 PyTorch 已分配和保留显存峰值、设备级总显存及宿主 RAM。WDDM 下 NVML 的进程显存可返回 `N/A`，本机已观察到。可用时读取 Windows 专用及共享 GPU 内存计数器，记录驱动与 CUDA 系统内存回退设置。结合 P95、超时与音频欠载判断部署余量，水位通过实测确定。[NVML](https://docs.nvidia.com/deploy/archive/R550/nvml-api/structnvmlProcessInfo__v1__t.html) · [Windows GPU 内存](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)

Windows 回放默认通过 PDH 每 500 ms 采样一次，只统计当前语音后端 PID 对应的 `GPU Process Memory` 实例。专用与共享用量分别以 MiB 保存。采样从模型加载后持续到回放结束，报告保留时间、观测次数和观测最大值。没有对应实例时读数留空。`--no-wddm-gpu-memory` 可关闭采样，用于核对采样开销或兼容受限环境。采样最大值与 PyTorch 分配器峰值各自保留。 [Microsoft PDH 文档](https://learn.microsoft.com/windows/win32/api/pdh/nf-pdh-pdhgetformattedcounterarrayw)

### 9.6 统一运行产物及配置

每次运行保存 `manifest.json`（Git SHA、基线与候选差异、实际引擎和权重、设备与精度、预加载状态、数据与评分器版本、分组哈希、回放方式），`samples.jsonl`（输入 ID、转录、意图、带时钟与采样点的事件、实际特征来源、维度、失败原因），`summary.json`（分层指标、分母、配对差值和区间）和 `report.md`。Manifest 还须记录实际 TurnGRU checkpoint、哈希和运行后端。每帧特征来源可能变动，应在样本事件中保留记录或汇总计数。

固定热机协议、重复次数、同卡进程、日志采样频率和随机顺序。只加载候选需要的模型完成预热，再进入热运行。更换引擎或精度时固定权重及功能，其他必要变化记为联合配置。

Pi 回放的 `report.json` 同时记录 Git 提交和工作树中实际参与评测的代码、配置及依赖锁文件的 `code_sha256`。回放前后校验该值及运行配置哈希，运行期间发生变化时本轮失败。跨版本比较为基线和候选保留各自哈希。

## 10. 样本量依据与扩样条件

样本量由最小有意义改进幅度、样本差异和统计可信度决定。首版规模用于工程筛查与估计参数，不保证能检出所有拟议验收幅度。

### 10.1 错误率、成功率等二元指标

| 旧版本 | 新版本 | 含义 |
|---|---|---|
| 正确 | 正确 | 保持正确 |
| 错误 | 正确 | 修复 |
| 正确 | 错误 | 新增错误 |
| 错误 | 错误 | 问题仍存在 |

配对比较重点统计修复与新增错误。设 $\delta$ 为期望检测的绝对改进幅度，$q$ 为新旧结果不一致的比例，$n$ 为独立配对样本数。在双侧显著性水平 5%、统计功效 80% 下，大样本近似为：

$$
n\approx\frac{7.84q}{\delta^2}
$$

假设试验得到 $q=0.1$：

| 目标改进 | 独立配对样本数（约） |
|---|---:|
| 10 个百分点 | 79 |
| 5 个百分点 | 314 |
| 3 个百分点 | 872 |
| 2 个百分点 | 1,960 |
| 1 个百分点 | 7,840 |

以上为独立配对二元事件相对零差异的规划近似值。正式试验用观察到的配对分歧与分组结构重估。MER/CER 应使用每条语音的编辑次数和参考单位数，按说话人、会话或原句重采样。P95 按配对重采样后重算两组分位数的差值。若要证明改善至少达到预设幅度，功效按真实改善与该幅度之间的差估计。[分组重采样](https://www.isca-archive.org/interspeech_2020/liu20c_interspeech.html)

24 个技术文本用于诊断明显问题，60–100 个交互事件用于首轮大幅改进筛查；在上述假设下，约 300 个以上独立样本才能较可靠地识别 5 个百分点变化。要检测 1–2 个百分点需明显扩样。

### 10.2 连续指标：延迟

令同一样本的配对差值为 $d_i=L_{new,i}-L_{old,i}$，配对差值标准差为 $\sigma_d$，目标平均延迟变化为 $\delta$：

$$
n\approx7.84\left(\frac{\sigma_d}{\delta}\right)^2
$$

假设 $\sigma_d=200$ ms：

| 目标平均延迟改善 | 独立配对样本数（约） |
|---|---:|
| 200 ms | 8 |
| 100 ms | 32 |
| 50 ms | 126 |
| 25 ms | 502 |

P95 不能直接套用均值样本量公式。100 次测量中仅约 5 次落在最慢 5% 区域；通过配对 Bootstrap 估计 P95 差值区间，正式验收优先扩展至数百次以上有效测量，并视尾部稳定性继续扩样。MER/CER 使用原始音频或会话级 Bootstrap 重算语料总编辑距离及分母，估计差异区间。

### 10.3 低概率严重错误

100 次推测生成测试零失败，仅证明本批未发现错误。零事件的近似 95% 单侧上界（Rule of Three）：

$$
p_{upper}\approx\frac{3}{n}
$$

| 零失败独立次数 | 错误率约 95% 上界 |
|---|---:|
| 60 | 5% |
| 100 | 3% |
| 300 | 1% |
| 600 | 0.5% |
| 3,000 | 0.1% |

错误工具调用、过期音频重播等还需要状态机约束、因果测试和确定性边界用例，不能仅依赖抽样。

### 10.4 分阶段扩样

1. 用已有数据及首批新增数据发现主要错误，估计配对不一致率、方差和样本相关性。
2. 根据预先指定的最小有意义改进幅度重新计算数量，针对关键指标扩充独立样本。
3. 冻结候选版本、正式验收样本量、主指标与门禁，再运行独立验收。避免每增加几十条就检验一次，直到结果显著。

按独立文本、原始音频、说话人或会话分组 Bootstrap。同一文本的音色、增强、重复运行不能视为独立样本。样本量表用于初始规划；若验收要求置信区间完全跨过最小有意义改善阈值，功效计算还需指定预期真实效果与该阈值的距离，而非直接套用对零差异的检验公式。持平及非劣效也需要相应功效规划。

## 11. 正式验收标准

每个实验预先指定主优化目标，并为其他指标设定最大可接受退化幅度。以下是首版拟议工程阈值，尚未按真实用户体验校准，并非公开 Benchmark 官方门槛。

| 指标 | 有意义的改善幅度 | 最大可接受退化 |
|---|---:|---:|
| ASR MER | 降低 2 pp | 增加 1 pp |
| 技术词召回率 | 增加 5 pp | 下降 2 pp，同时核对术语误报与无术语句分母 |
| 通用中文 CER | 降低 1 pp | 增加 1 pp |
| TTS 回转 MER | 降低 2 pp | 增加 1 pp |
| TTS 自然度 MOS（1–5） | 增加 0.2 分 | 下降 0.2 分 |
| EOT 判定延迟 | 缩短 100 ms | 增加 100 ms |
| 句中误截断率 | 降低 3 pp | 增加 1 pp |
| 打断成功率 | 增加 5 pp | 下降 1 pp |
| 实际可听停止 P95 | 缩短 100 ms | 增加 100 ms |
| 附和误取消率 | 降低 3 pp | 增加 1 pp |
| E2E 有效语音延迟 | 缩短 100 ms | 增加 100 ms |
| 系统峰值显存 | 减少 256 MB | 增加 256 MB |

pp 为百分点。显存绝对上限取决于操作系统和其他 GPU 进程；即使增加不足 256 MB，导致 OOM 或音频卡顿也不通过。推测额外 token 成本单独报告，因 LLM 后端差异暂不设统一上限。

### 11.1 工程晋级与正式结论

运行前为一次实验指定主指标、最小有意义提升、等效区间和副作用的最大可接受退化。差值统一换算为正数表示改善，报告时保留原始单位及配对区间。

**工程晋级。** 主指标的区间支持收益方向，且点估计达到最小有意义幅度，同时关键副作用通过门槛时，可晋级下一轮。只触及单项相对延迟或显存目标的候选可按第 6.3 节进入有预算的组合试验。硬失败终止晋级。

**正式验收。** 在独立数据上判定。当预先要求证明「至少改善某幅度」时，主指标置信区间下界须达到该幅度。

| 结论 | 条件 |
|---|---|
| **有提升** | 独立验收的主指标区间达到预设的最小改善幅度，关键副作用满足非劣效要求 |
| **持平** | 主指标整个区间位于预设等效区间内，关键门禁通过 |
| **退化** | 区间支持超过可接受退化幅度，或违反确定性硬门禁 |
| **证据不足** | 区间太宽、关键副作用尚未证明可接受，或评分数据不足 |

若工程筛选中 MER 点估计降低 3 pp，95% 区间支持降低 0.4–5.6 pp，且关键副作用通过，可以晋级。若正式要求至少降低 2 pp，同样的区间应判证据不足。二元事件可用配对 McNemar 或按独立分组估计区间。若有多个主指标，预先声明顺序或多重比较控制方法。

发布阶段用同一份冻结锁汇总软件回放、物理回环和三次长时稳定性报告。策略中的 `resources` 以 MiB 声明显存预算，键名使用 `torch_reserved_mib`、`wddm_dedicated_mib` 或 `wddm_shared_mib`。替换 ASR 时附上 `--asr` 的组件验收报告，替换 TTS 时附上 `--listening` 的正式听评报告。缺少证据时可先产出报告，相关项显示证据不足。超过冻结预算或有门禁判定为退化时，发布结论为退化。

正式发布用 §8 的系统清单登记同一份发布锁。更换 ASR 时，把 §13.1 的 `--asr-held-out` 和 `--asr-audit` 加到系统冻结命令，同时在同一策略中声明 `asr` 门槛。更换 TTS 时，同样把 `--tts-held-out` 和 `--tts-used` 加到冻结命令，并声明 `listening` 门槛。组件评分使用发布锁、同一策略和锁中完整的 `ASR:TTS` 配置。

冻结后先生成发布验收清单。预检核对代码、策略、留出清单及其音频的哈希，用评分器的校验检查门槛、真机任务分组和留出集登记，再列出需提交的报告。整个过程只读取本地文件。

```powershell
& $py -m evaluation.acceptance_report --lock 'outputs/acceptance/lock.json' --policy 'outputs/acceptance/policy.json' --preflight 'data/eval_sets/system/acceptance/manifest.jsonl' --out 'outputs/acceptance/preflight.json'
& $py -m evaluation.acceptance_report --lock 'outputs/acceptance/lock.json' --policy 'outputs/acceptance/policy.json' --system 'data/eval_sets/system/runs/acceptance-result/comparison.json' --hardware 'outputs/device/paired.json' --stability 'outputs/device/stability-result.json' --out 'outputs/acceptance/release.json'
```

## 12. 前后对比报告示例

> 以下为虚构数据及示例置信区间，仅展示格式，不是 VoiceAgent 实测结果。正式区间必须由逐样本数据计算。

### EXP-TURN-001：缩短 EOT 静音阈值

| 实验信息 | 内容 |
|---|---|
| 优化组件 | 轮次判定 |
| Baseline | 静音阈值 600 ms |
| Candidate | 静音阈值 400 ms |
| 优化目标 | 有效接话延迟 P50 缩短至少 100 ms |
| 副作用门禁 | 误截断率最多增加 1 pp |
| 设备 | RTX 5070 Laptop 8 GB |
| 数据 | 200 个正常结束事件 + 200 个句中停顿事件 |
| 对照 | 相同音频、模型、配对回放 |

| 指标 | Baseline | Candidate | 变化 | 判定 |
|---|---:|---:|---:|---|
| EOT P50 | 642 ms | 438 ms | −204 ms | 提升 |
| EOT P95 | 735 ms | 526 ms | −209 ms | 提升 |
| 有效语音 P50 | 1,420 ms | 1,224 ms | −196 ms | 提升 |
| 有效语音 P95 | 2,160 ms | 1,984 ms | −176 ms | 证据不足 |
| 句中误截断率 | 2% | 6% | +4 pp | 退化 |
| 错误截断事件 | 4/200 | 12/200 | +8 | 退化 |
| 最终回答成功率 | 96% | 93% | −3 pp | 证据不足 |
| 峰值显存 | 4,820 MB | 4,825 MB | +5 MB | 证据不足 |

示例配对 Bootstrap 区间：

| 指标 | 变化 | 95% 置信区间 |
|---|---:|---:|
| EOT P50 | −204 ms | −220 至 −183 ms |
| EOT P95 | −209 ms | −249 至 −163 ms |
| 有效语音 P50 | −196 ms | −230 至 −161 ms |
| 有效语音 P95 | −176 ms | −340 至 +30 ms |
| 句中误截断率 | +4 pp | +1.5 至 +7.0 pp |

**用户收益与代价：** 典型响应（P50，中位数）提前约 196 ms，但每 200 次句中停顿净增 8 次错误截断。每 100 次被测句中停顿增加约 4 次截断风险；分母是停顿事件，不是日常对话次数。正式报告应附上新错、修复及保持错误的配对计数，并区分错误提交与实际可听抢话。

| Bad Case | 用户输入 | 旧版本 | 新版本 |
|---|---|---|---|
| P-014 | 给我讲一下……encoder 的输出 | 等待 | 提前提交 |
| P-027 | 我想知道这个……模型的参数量 | 等待 | 提前提交 |
| P-083 | 这个 attention……它的计算过程是什么 | 等待 | 提前提交 |

**结论：局部速度提升，整体回归验收不通过。** 误截断率超出容许范围。后续考虑语义完成度判断，使完整句快速接话，未完成句继续等待。

正式报告附逐样本结果、错误录音、实验配置、模型版本、数据版本、统计区间与运行环境。对于没有计算区间或缺乏预设判定门槛的指标，不作确证结论。

### 12.2 EXP-ASR-001：单组件替换示例

以下均为虚构点估计和示例区间，展示组件与系统两层结果如何一起决策。单位 pp 为百分点。

| 评测层 | 指标 | Baseline | Candidate | 差值 | 判定 |
|---|---|---:|---:|---:|---|
| Component | 通用 CER | 12% | 7% | −5 pp | 待区间验证 |
| Component | 真人混说 MER | 24% | 13% | −11 pp | 提升（示例 CI −15 至 −7 pp） |
| Component | 技术词召回率 | 65% | 90% | +25 pp | 待区间验证 |
| Component | ASR RTF | 0.35 | 0.48 | +0.13 | 变慢，点估计 |
| System | 有效语音 P50 | 1,200 ms | 1,350 ms | +150 ms | 退化（示例 CI +110 至 +190 ms） |
| System | 打断成功率 | 75% | 92% | +17 pp | 提升（示例 CI +8 至 +24 pp） |
| System | 句中误截断率 | 3% | 3% | 0 pp | 无区间，证据不足 |
| System | 同卡峰值显存 | 4.2 GB | 5.1 GB | +0.9 GB | 超出拟议增量门槛，需进一步验收 |

用户收益为识别准确率及打断可靠性提高，代价为约 150 ms 典型响应延迟及 0.9 GB 峰值显存增加。依据预设门禁，该例不直接替换基线；可作为明确取舍的候选，在组合阶段验证轻量 TTS 或其他配置能否消除代价，但不得事后放宽此次单组件验收规则。

## 13. 实施顺序与验收

| 阶段 | 交付 | 完成标准 |
|---|---|---|
| P0a · 冻结输入与实际运行配置 | 既有 502 条和 B12/B13 用例的哈希及分组。录制 20–30 个真人技术表达作试点，并预留独立采集任务 | 缺失或变更的素材能被识别。每轮报告实际 backend、权重、设备、TurnGRU 及预加载状态 |
| P0b · ASR 专项 | 复用离线入口，接入 MER、逐次术语召回与误报。加入可取得的 ASCEND 子集。先做基线 A/A，再固定其余条件做一次 ASR A/B | 从逐例结果复算分来源指标、漏报误报及配对差值。A/A 用于估计基础时间波动 |
| P0c · 真实 Pi 系统回放 | 在首轮 ASR A/B 的同时，用 15–20 个带尾点和预期动作的用例走生产 Pi 控制器与 Python 服务 | 能报告 final、提交、软件首音、错误截断、打断成功、附和误取消、超时和资源。列出配对新增错误数。物理播放指标按实测状态填写 |
| P1 · TTS 与组合 | 接入 Seed-TTS-Eval 独立评分、技术回复盲听和 HumDial 中文交互。评估 Melo / Qwen3。先跑固定 EOT 的 2×2 ASR/TTS 组合 | 复用同一输入和报告协议，解释单项与组合的差异。TensorRT 通过组件验证且接入运行时后可参加组合 |
| P2 · 独立发布验收 | 冻结候选，用留出说话人或个人独立会话、设备回环，以及定义明确的发布门槛 | 按第 11 节给出收益、代价和结论，保留失败样本和资源读数 |

**每次开发改动。** 跑受影响模块的离线或快速回放，再跑相关核心实时用例。**模型晋级。** 跑对应完整组件集和约 70 个固定系统场景。**里程碑。** 进行独立进程多轮交替、留出验收、硬件回环和盲听。430 条约 26 分 04 秒，以实时方式跑 6 遍，仅音频播放就约 2 小时 36 分。先以日常约 3 分钟、晋级约 15–25 分钟为预算，通过实际运行校准。新入口跑通后再更新 `AGENTS.md` 的模块映射。

以下开发入口使用本地模型和语料缓存。每次实验用新的输出目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m evaluation.asr.qwen3_benchmark --corpus data/eval_sets/asr/qwen3-asr-technical-v1 --engine whisper_base --out outputs/benchmark-pilot/asr-base.json
& $py -m evaluation.asr.qwen3_benchmark --corpus data/eval_sets/asr/qwen3-asr-technical-v1 --engine qwen3_asr --baseline outputs/benchmark-pilot/asr-base.json --out outputs/benchmark-pilot/asr-candidate.json
& $py -m evaluation.asr.replay_realtime --corpus data/eval_sets/asr/asr-realtime-corpus --asr-engine whisper_base --out outputs/benchmark-pilot/kernel-replay.json
npm test -- tests/ts/pi-voice.test.ts
```

离线报告保留旧 CER 和单词命中，并新增 MER、逐次术语召回与误报。系统 A/B 需检查实际输入 TurnGRU 的特征。独立录制的系统用例可用 `--reviewed <manifest.jsonl> --split acceptance` 读取第 9.2 节格式，输入为 16 kHz 单声道 PCM16 WAV。该入口要求人工复核尾点、按会话和任务组检查回归与验收重叠，输出软件端点指标。正式候选选择和实际硬件验收按第 11 节执行。第 12 节数值是格式示例。

### 13.1 开发版入口

以下命令从仓库根目录运行，准备本机模型后使用新的输出目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m evaluation.runner --mode component --suite asr --baseline whisper_base --candidate qwen3_asr --corpus data/eval_sets/asr/qwen3-asr-technical-v1 --corpus data/eval_sets/asr/qwen3-asr-public-v2 --out outputs/benchmark-asr-ab
& $py -m evaluation.runner --mode system --suite core --baseline whisper_base:melo --candidate whisper_turbo:melo --out data/eval_sets/system/runs/benchmark-system-ab
& $py -m evaluation.runner --mode component --suite tts --baseline melo --candidate qwen3 --out data/eval_sets/tts/runs/benchmark-tts-ab
& $py -m evaluation.runner --mode combination --suite core --baseline whisper_base:melo --candidate whisper_turbo:qwen3 --out data/eval_sets/system/runs/benchmark-2x2
& $py -m evaluation.runner --mode compare --suite core --baseline 'outputs/before/report.json' --candidate 'outputs/after/report.json' --out outputs/benchmark-code-ab
```

ASR 组件对照会在输出目录写 `comparison.json`。它按 `--corpus` 分别列出基线、候选、差值、配对 MER 和有标注时的逐次术语召回区间。CER、WER、解码延迟和 RTF 保留各自的原始单位。两份逐样本报告仍单独保存。已有报告可用 `evaluation.runner --mode compare --suite asr` 生成同样的对照，无需重新推理。

修改 VAD 或判停参数时，可对同一 ASR、TTS 和评测集分别运行 `evaluation.end_to_end.run_pi_replay`。候选运行通过 `--config` 传入改动后的完整 YAML，再用 `--mode compare` 配对两份报告。报告保存两份配置各自的 SHA-256。回放输入包含固定的句尾静音，测试更长的判停阈值时需要准备满足该时长的输入。

连续会话在同一 `session_id` 中以 `turn_index` 标注 3 至 5 个严格有序的用户回合。每个会话只连接一次 Pi 与 WebSocket，回复使用固定文本并经实际 TTS。打断回合验证下一次响应收到**被打断回合**的已听前缀和未听内容，后续正常发言等播放恢复空闲。会话报告保留失败回合和旧音频是否在后续回放中重现。中文脚本现有 12 个会话、56 轮。新增场景覆盖 KV cache、数据库慢查询、WebSocket 超时、混合精度、音频重采样、网关状态码和 attention mask。每次复测读取已经冻结的 WAV。

```powershell
$prompts = Get-Content -Encoding utf8 'evaluation/end_to_end/conversation_prompts.tsv'
New-Item -ItemType Directory -Force -Path 'data/eval_sets/system' | Out-Null
$prompts[0..21] | Set-Content -Encoding utf8 'data/eval_sets/system/conversation-prompts-01-05.tsv'
@($prompts[0]) + $prompts[22..56] | Set-Content -Encoding utf8 'data/eval_sets/system/conversation-prompts-06-12.tsv'
& $py -m evaluation.tts.benchmark synthesize --engine qwen3 --prompts 'data/eval_sets/system/conversation-prompts-01-05.tsv' --out 'data/eval_sets/system/conversation-qwen3-01-05'
& $py -m evaluation.tts.benchmark synthesize --engine qwen3 --prompts 'data/eval_sets/system/conversation-prompts-06-12.tsv' --out 'data/eval_sets/system/conversation-qwen3-06-12'
& $py -m evaluation.end_to_end.build_conversations --synthesis 'data/eval_sets/system/conversation-qwen3-01-05' --synthesis 'data/eval_sets/system/conversation-qwen3-06-12' --out 'data/eval_sets/system/voice-agent-conversations-v2'
& $py -m evaluation.runner --mode system --suite core --baseline whisper_turbo:melo --candidate qwen3_asr:melo --reviewed 'data/eval_sets/system/voice-agent-conversations-v2/manifest.jsonl' --out 'data/eval_sets/system/runs/conversation-system-ab-12'
```

已有前五个会话的合成产物时，直接使用该目录作为第一个 `--synthesis`，复用原 WAV。构建器要求各批次的模型来源相同，清单为每轮保留对应的源音频和合成清单哈希。本地冻结的 v2 清单 SHA-256 为 `4d19c49469af5f3258744accdda93a6d6d37cc6fc7c97e6c2f3a16258a2179d7`，含 29 轮普通响应、15 轮打断后接话、6 轮附和和 6 轮纯停止。

系统默认集有 15 个合成用例，采用生产 Pi 控制器及 WebSocket，回放输出在软件队列采集。语音尾点为能量代理，绝对延迟用于工程定位。`software_first_audio_ms` 记录任意首音。`software_content_first_audio_ms` 记录约定内容句的首个非静音采样点，按回复代次和合成请求的句序号归因。通过用例且语音尾点之后的观测另计入 `software_valid_content_first_audio_ms`。例如固定回复中的「我来看看这个问题」计入任意首音，「接下来检查模型的输出和运行参数」计入内容首音。内容句开始前被打断或未观测到内容时保留空值。连续会话在原有回合节奏下记录，允许在以后回合采到前一回合的内容首音。旧报告的 `software_valid_first_audio_ms` 口径沿用，真实 LLM 回复的意图仍需单独判断。

TTS 首版固定文本由项目提供，使用独立进程中的 Whisper Turbo 作评分器。Seed-TTS-Eval 官方评分和真人盲听按第 3.3 节接入。

系统实验可在运行前传入 `--timing-policy <JSON>`，将主指标、退化容许值和最少分组数随报告保存。脚本按第 11.1 节区分回归阶段与验收阶段的时延判定。发布仍需要行为、资源及真机门禁。以下示例使用能量代理的工程回归口径。

报告同时列出预期回复数、两侧通过数、共同通过数、内容缺失和超时。时延仍在双方可配对的用例上计算。固定回放要求普通回复播出约定的内容句；连续会话中，后续预期打断实际取消了原回复时，单列为预期中止。打断检查取消后 100 ms 内停声，并观察至少 200 ms 静音。附和要求原回复在用户尾音后 1 秒内有可听输出，或在该观察窗内确认自然播完。

带独立验收锁的 Pi 对照报告将 `decision_scope` 标为 `software_replay`，判定范围为软件回放。

```json
{
  "require_no_new_failures": true,
  "anchor": "energy_proxy",
  "primary": "software_valid_first_audio_ms.p50",
  "timing": {
    "software_valid_first_audio_ms.p50": {
      "minimum_gain_ms": 100,
      "max_regression_ms": 100,
      "minimum_clusters": 10
    }
  }
}
```

`software_first_audio_ms` 保留提前抢话的负值用于诊断，`software_valid_first_audio_ms` 只纳入通过预期动作并在尾点之后产生首音的用例。系统回放的回复文本由固定宿主提供。

`--timing-policy` 也接受 `behavior` 判定。键名使用报告中的失败指标，例如 `mid_pause_cutoff`，改善与容许退化以百分点传入 `minimum_gain_pp`、`max_regression_pp`，`minimum_clusters` 指明最小独立组数。它可以用于主指标或副作用。自动晋级须冻结 `require_no_new_failures: true` 并使用新版回放，两侧间任何新增失败都阻止候选晋级。缺少声明或使用旧回放时，时延专项结论仍见 `timing_verdict`。工程复查可将策略传给 `--mode compare`，独立验收的策略须在运行前冻结。

`evaluation.pareto --policy <JSON> --report <报告> --report <报告> --out <文件>` 可筛选同一协议、清单、分组口径和语言的配置。自动淘汰须声明 `require_no_new_failures: true` 并使用新版回放。第一个报告是固定基线，相对它新增失败的候选被排除，候选之间的淘汰也不能引入新增失败。`objectives` 中可指定时延目标或 `behavior.<失败指标>`，分别用毫秒、百分点填写 `minimum_gain`、`max_worse` 和最小组数 `minimum_clusters`，并指定 `anchor`。每个目标只使用所有合格配置都能评估的共同用例。置信区间不足时保留候选。可另外声明 `max_torch_reserved_mib`、`max_wddm_dedicated_mib` 或 `max_wddm_shared_mib` 作为资源预算。声明预算后，缺少对应读数或超过预算的配置被排除。

`evaluation.tts.seed_score` 可把保存的合成音频交给 [Seed 官方中文评分脚本](https://github.com/BytedanceSpeech/seed-tts-eval/blob/752f4297f090c46bb1a55a1f7439e5944ddefe8d/run_wer.py)，超出或缺少样本会报错。入口接收 `--python`、`--script`、`--synthesis` 和 `--out`，并支持通过 `--packages` 使用隔离的评分依赖和通过 `--model-root` 读取本地 Paraformer 权重。报告记录文件哈希、逐句结果和官方口径的逐句 CER 均值。固定音色模式可评估可懂度，零样本音色相似度要求模型具备参考语音条件生成能力。

`evaluation.tts.build_seed_prompts` 从[固定版本的中文清单镜像](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/tree/8f5e1aa2a35d42f42e940074c1983358b9491f89/zh)提取目标文本，校验 `meta.lst` 和 `hardcase.lst` 的原始哈希。`regression.tsv` 有 60 个普通文本、30 个困难文本和 12 个项目文本。`expanded-regression.tsv` 有 130 个文本，其中 40 个为项目技术文本。`held-out-seed.tsv` 预留 120 个普通文本和 60 个困难文本，按归一化文本和源记录组检查与回归清单的重叠。公开清单的评测口径为固定音色生成。日常冒烟可继续用项目的 12 条文本。

公开 Seed 留出使用 `tts` 策略和 `--tts-held-out` 冻结自动评分文本。首次运行登记了 180 个独立文本组，包括 120 个常规文本、30 个绕口令和 30 个重复词文本。三份已用文本清单同时登记，包含已评分的技术留出。Melo 与 Qwen3 按锁分别合成，再用同一固定 Paraformer 评分，预先指定的逐句平均 CER 改善门槛为 2 个百分点。正式技术盲听继续用下文的 60 条技术文本及其 `listening` 策略。

`held-out-technical.tsv` 另存 60 条新编的中文技术回复，按模型结构、协议、数据、音频、数字与长解释各取 10 条。构建时检查文本归一化后与 130 条回归文本和 180 条 Seed 留出文本无重叠。这个集合只在候选配置冻结后用于技术 TTS 验收。

`evaluation.tts.panel export` 按 `listening.tsv` 为 60 个文本各准备两条音频，统一导出为 24 kHz 单声道 PCM16。三位听评者各自获得随机顺序、独立 A/B 映射的目录。只发对应的 `listener-XX`，由听评者对自然度、发音和断句分别打 1–5 分，并填整体偏好 `a`、`b` 或 `tie`。`evaluation.tts.panel score --key ... --out ... <各评分表>` 校验每人完成全部样本，计算配对分差和同时重采样听评者与文本组的 95% 区间。模型映射 `key.json` 由组织者保管。

```powershell
& $py -m evaluation.tts.build_seed_prompts --standard 'data/raw/seed-tts-eval/meta.lst' --hard 'data/raw/seed-tts-eval/hardcase.lst' --out 'data/eval_sets/tts/tts-seed-suites-v1'
& $py -m evaluation.runner --mode component --suite tts --baseline melo --candidate qwen3 --prompts 'data/eval_sets/tts/tts-seed-suites-v1/regression.tsv' --out 'data/eval_sets/tts/runs/tts-seed-ab'
& $py -m evaluation.tts.panel export --baseline 'data/eval_sets/tts/runs/tts-seed-ab/1-melo' --candidate 'data/eval_sets/tts/runs/tts-seed-ab/2-qwen3' --selection 'data/eval_sets/tts/tts-seed-suites-v1/listening.tsv' --out 'data/eval_sets/tts/tts-panel'
```

正式技术盲听可以单独冻结。`policy.json` 的 `listening` 声明至少 3 位听评者、60 个独立文本组，以及自然度 MOS 的主门槛。自然度沿用第 11 节的 0.2 分最小改善和最大允许退化。导出时匹配两份合成清单与锁，评分时核对留出文本和组织者保管的原始 WAV。请把各自的 `listener-XX` 目录交给听评者，组织者保留原始目录和内部映射，回收填写后的评分表。

```json
{
  "listening": {
    "minimum_listeners": 3,
    "minimum_prompt_groups": 60,
    "metrics": {"naturalness": {"minimum_gain": 0.2, "max_regression": 0.2}}
  }
}
```

```powershell
$suite = 'data/eval_sets/tts/tts-seed-suites-v2'
$root = 'data/eval_sets/tts/tts-held-out-technical'
$selection = "$suite/held-out-technical.tsv"
& $py -m evaluation.acceptance --baseline whisper_turbo:melo --candidate whisper_turbo:qwen3 --policy "$root/policy.json" --tts-held-out $selection --tts-used "$suite/expanded-regression.tsv" --tts-used "$suite/listening.tsv" --out "$root/lock.json"
& $py -m evaluation.tts.benchmark synthesize --engine melo --prompts $selection --out "$root/melo" --acceptance-lock "$root/lock.json" --side baseline
& $py -m evaluation.tts.benchmark synthesize --engine qwen3 --prompts $selection --out "$root/qwen3" --acceptance-lock "$root/lock.json" --side candidate
& $py -m evaluation.tts.panel export --baseline "$root/melo" --candidate "$root/qwen3" --selection $selection --out "$root/panel" --acceptance-lock "$root/lock.json"
& $py -m evaluation.tts.panel score --key "$root/panel/key.json" --out "$root/ratings.json" --acceptance-lock "$root/lock.json" --policy "$root/policy.json" $completedSheets
```

运行前把策略保存为 `$root/policy.json`。`$completedSheets` 是三份完整评分表的路径数组。报告保留锁、盲听包和评分表的哈希，并单独给出发音、断句及偏好结果。

历史运行的评分说明保存在 `data/eval_sets/tts/tts-held-out-technical-v1/listening-instructions.md`，可随各听评目录发放。新听评包按上面的命令生成到 `data/eval_sets/tts/`。

Seed 官方评分报告可用 `evaluation.tts.seed_score --compare <基线报告> <候选报告> --out <配对报告>` 比较。配对时校验权重、输入与目标文本，按来源分层并按文本组重采样。逐句平均 CER 与项目评分器的语料 CER 分别保留。

需要检查流式分句时，用 `python -m evaluation.end_to_end.run_pi_replay --asr whisper_turbo --tts melo --limit 1 --streamed-tts --out <新目录>`，然后仅更换 `--tts` 和输出目录复跑 Qwen3。Pi 以 65 ms 的间隔接收同一段中文技术回复，记录实际投递偏差和生产分句。逐条报告的 `tts_stream` 记录从第一个文本增量到首个合成请求和首段软件可听音频的时间，以及各段播放完整性和相邻可听段之间的间隔。可听间隔包含模型生成与文本自然停顿，设备欠载由真机采集验证。

本机已有 TensorRT 引擎时，可用 `python -m evaluation.runner --mode component --suite tts --baseline qwen3 --candidate qwen3_trt --prompts evaluation/tts/prompts.tsv --out <新目录>`。命令顺序运行两个独立合成进程，再用同一个固定 Whisper Turbo 回转评分。TensorRT 合成清单记录权重版本、构建时的 TensorRT 版本、三份引擎文件和清单的哈希。

扩充固定清单时，可用 `evaluation.tts.seed_score --prompts <完整清单> --part <合成目录> <评分报告> --part <新增批次合成目录> <新增批次评分报告> --out <汇总报告>` 复用已评的音频。合并时逐条核对目标文本、分组、WAV 和评分来源哈希，要求全部覆盖且批次互不重复。合并报告只汇总可懂度。TTFA 和 RTF 保留在对应的实测批次。固定 Whisper 评分的配对报告另给出技术词逐次召回、误报次数及配对区间，结果仍需与人工发音评分互证。

ASCEND 真人混说回归集可从[固定版本的官方验证分片](https://huggingface.co/datasets/CAiRE/ASCEND/resolve/737e9800ae31be9932ba8464c80366559bd28424/main/validation-00000-of-00001.parquet)重建。将分片存入 `data/raw/ascend/`，用 `--out` 指定生成目录。构建需要 PyArrow，当前筛选得到 137 条、3 名说话人。ASR 命令的 `--corpus` 指向生成目录。

公开 ASR 留出集使用[同版本的官方测试分片](https://huggingface.co/datasets/CAiRE/ASCEND/resolve/737e9800ae31be9932ba8464c80366559bd28424/main/test-00000-of-00001.parquet)，也存入 `data/raw/ascend/`。在 316 条合格录音中，按原始 ID 的固定哈希从两名留出说话人各取 100 条。构建时检查说话人、规范化文本和音频哈希与验证分片的重叠。留出清单封存给已冻结的候选。两名说话人限制了跨人的结论，ASR 留出结果需与自采技术语音分开报告。

```powershell
$ascend = 'data/raw/ascend'
$asrData = 'data/eval_sets/asr'
& $py -m evaluation.asr.build_ascend_corpus --parquet "$ascend/validation-00000-of-00001.parquet" --out "$asrData/ascend-zh-mixed-v1"
& $py -m evaluation.asr.build_ascend_corpus --split test --parquet "$ascend/test-00000-of-00001.parquet" --regression "$asrData/ascend-zh-mixed-v1" --out "$asrData/ascend-zh-mixed-held-out-v1"
```

将 200 条留出与 8 份已用清单复核，未发现规范化文本、音频指纹、原始 WAV 文件名或 ASCEND 说话人重复。ASCEND 的行号在每个官方分片内计数，`session_id` 是录音中的阶段序号。复核时以分片加行号定位条目，以说话人加阶段分组，并用原 WAV 文件名校验片段。公开字段不足以证明对话搭档隔离，模型预训练来源仍未知。报告位于 `outputs/benchmark-v21/asr-ab/ascend-test-200-audit.json`。[官方生成脚本](https://huggingface.co/datasets/CAiRE/ASCEND/discussions/3/files) · [ASCEND 论文](https://aclanthology.org/2022.lrec-1.788/)

以下命令重建审计报告。新增参与调参的语料时，用额外的 `--used` 登记其清单。

```powershell
$datasets = 'asr/ascend-zh-mixed-v1','asr/qwen3-asr-technical-v1','asr/qwen3-asr-public-v2','system/voice-agent-system-70-zh-v1',
            'system/voice-agent-conversations-v2','system/humdial-cn-regression-v1','system/full-duplex-v15-pi-v1','system/voice-agent-controlled-v1'
$used = foreach ($dataset in $datasets) { '--used'; "data/eval_sets/$dataset/manifest.jsonl" }
& $py -m evaluation.asr.audit_ascend_holdout --held-out 'data/eval_sets/asr/ascend-zh-mixed-held-out-v1' --validation-shard 'data/raw/ascend/validation-00000-of-00001.parquet' --test-shard 'data/raw/ascend/test-00000-of-00001.parquet' @used --out 'outputs/ascend-holdout-audit.json'
```

ASR 组件验收使用已冻结的 `asr` 策略。`minimum_groups` 指有可评估混说样本的说话人数。ASR、系统时延与行为、Pareto 筛选和硬件回环的配对百分位 Bootstrap 至少需要 10 个独立组，策略可以提高最低组数。低于 10 组时保留点估计并将区间置空，依赖该区间的门禁判为证据不足。

```json
{"asr": {"max_regression_pp": 1, "minimum_groups": 10}}
```

此策略用于验证非劣效。候选减基线的配对 MER 区间上界在 +1 pp 以内时判 `noninferior`。若验收目标明确要求改善至少 2 pp，另填 `minimum_gain_pp: 2`，整个区间达到该幅度才判 `improved`。

用自采真人语音做正式验收时，将录制工具生成的 `manifest.jsonl` 连同已用语料清单通过 `--reviewed <manifest.jsonl> --used <已用清单> --mode cross-speaker` 登记。使用同一个锁运行 ASR 组件，`--corpus` 指向该清单所在目录。ASR 仅对验收分片中有中英文混说的真人语句计算配对 MER，按说话人分组。

下列命令保留两名 ASCEND 说话人的可复现对照。其正式判定为 `insufficient_evidence`。

```powershell
$corpus = 'data/eval_sets/asr/ascend-zh-mixed-held-out-v1'
$audit = 'outputs/ascend-holdout-audit.json'
$policy = 'outputs/acceptance/asr-policy.json'
$lock = 'outputs/acceptance/asr-lock.json'
& $py -m evaluation.acceptance --baseline whisper_turbo:melo --candidate qwen3_asr:melo --policy $policy --asr-held-out "$corpus/manifest.jsonl" --asr-audit $audit --out $lock
& $py -m evaluation.runner --mode component --suite asr --split acceptance --baseline whisper_turbo --candidate qwen3_asr --corpus $corpus --policy $policy --acceptance-lock $lock --out 'outputs/acceptance-asr-result'
```

两次推理各用一个离线进程。`acceptance.json` 记录配对 MER、判定、锁及两份原始报告的 SHA-256，原始报告保留失败语句和实际模型配置。

下载 HumDial 官方归档后，使用以下命令重建清单并回放。生成器先校验官方归档的 SHA-256。回放按用例和内容哈希配对。该版本的 `manifest.jsonl` 的 SHA-256 是 `ec5d11e7504b3a72b881476b72e590f063549aa305fffde8bd4a969d7e233172`。

```powershell
& $py -m evaluation.end_to_end.build_humdial_corpus --zip 'data/raw/humdial/Humdial-Track2-Test.zip' --out 'data/eval_sets/system/humdial-cn-regression-v1'
& $py -m evaluation.runner --mode system --suite core --baseline whisper_base:melo --candidate whisper_turbo:melo --reviewed 'data/eval_sets/system/humdial-cn-regression-v1/manifest.jsonl' --out data/eval_sets/system/runs/benchmark-humdial-ab
```

有了上述 HumDial 清单和已冻结的技术语音后，可以重建 40 个可控用例。24 个停顿用例由三条原录音各衍生八档间隔。12 个 VAD 用例由四条技术录音各衍生干净、衰减 20 dB 及标称 5 dB SNR 加噪版本，另有 4 个纯噪声对照。报告以原录音分组，分开统计内部提前判停、提前提交和提前首音。噪声暴露包含回放首尾静音。

真实背景人声专项复用已冻结的 AISHELL-1 切片。六条技术问句各有干净、混入另一名普通话说话人（目标声高 5 dB）和仅背景语音三种版本。三种版本共享目标录制组，并保存两路原始 WAV 的哈希。目标起止点按干净音源确定，背景单独播放时预期不提交。这组固定数字混音用于工程回归。

```powershell
& $py -m evaluation.end_to_end.build_background_speech --technical data/eval_sets/asr/qwen3-asr-technical-v1 --public data/eval_sets/asr/qwen3-asr-public-v2 --out data/eval_sets/system/voice-agent-background-speech-v1
& $py -m evaluation.end_to_end.run_pi_replay --asr whisper_turbo --tts melo --reviewed 'data/eval_sets/system/voice-agent-background-speech-v1/manifest.jsonl' --out data/eval_sets/system/runs/background-speech-pi
```

```powershell
& $py -m evaluation.end_to_end.build_controlled_corpus --humdial data/eval_sets/system/humdial-cn-regression-v1/manifest.jsonl --technical data/eval_sets/asr/qwen3-asr-technical-v1 --out data/eval_sets/system/voice-agent-controlled-v1
& $py -m evaluation.end_to_end.run_pi_replay --asr whisper_base --tts melo --reviewed 'data/eval_sets/system/voice-agent-controlled-v1/manifest.jsonl' --out data/eval_sets/system/runs/controlled-baseline
```

用三套已冻结的本地语音、清单和 HumDial 原归档组装 70 个单场景。此版清单 SHA-256 为 `3d624d2b01fb55af673b861846b58fec35e1cdba3354875790fdc59c91b088b4`。备齐上述本地素材后，按以下命令重建数据集并比较引擎。

```powershell
& $py -m evaluation.end_to_end.build_system_corpus --humdial-zip 'data/raw/humdial/Humdial-Track2-Test.zip' --technical data/eval_sets/asr/qwen3-asr-technical-v1 --ascend data/eval_sets/asr/ascend-zh-mixed-v1 --controlled data/eval_sets/system/voice-agent-controlled-v1/manifest.jsonl --out data/eval_sets/system/voice-agent-system-70-zh-v1
& $py -m evaluation.runner --mode system --suite core --baseline whisper_base:melo --candidate whisper_turbo:melo --reviewed 'data/eval_sets/system/voice-agent-system-70-zh-v1/manifest.jsonl' --out 'data/eval_sets/system/runs/system-70-asr-ab'
```

从公开镜像保存 `user_interruption.zip`、`user_backchannel.zip` 和 `talking_to_other.zip` 后，以下命令建立英文补充集。`--language en` 固定这一批的 Whisper 识别语言；背景语音与中国用户技术问答仍分别报告。

```powershell
& $py -m evaluation.end_to_end.build_full_duplex_corpus --archives 'data/raw/full-duplex-v15' --out 'data/eval_sets/system/full-duplex-v15-pi-v1'
& $py -m evaluation.end_to_end.run_pi_replay --asr whisper_base --tts melo --language en --reviewed 'data/eval_sets/system/full-duplex-v15-pi-v1/manifest.jsonl' --out data/eval_sets/system/runs/full-duplex-base
node node_modules/vite-node/vite-node.mjs --config vitest.config.ts evaluation/end_to_end/speculative_replay.ts outputs/speculative-controller.json
```

`evaluation.interruption.echo_benchmark --far <远端 WAV> --near <近端 WAV> --out <报告 JSON>` 使用生产麦克风回声门控，同一数字回声下对照开关。纯回声段报告 ERLE，双讲段报告近端参考信号相对误差。回声路径由固定的延迟和增益生成，物理回环仍需单独采集。

系统报告可重比同一数据和协议下的两份跨版本产物，按实际可配对的样本汇报延迟，并按说话人或会话分组估计区间。无说话人或会话的合成样本按参考文本分组。2×2 报告中，ASR 与 TTS 的交互差值只使用四组都有观测的样本。

### 13.2 首轮实测

| 回归集 | 对照 | 结果 |
|---|---|---|
| 72 条合成技术表达 | Whisper base A/A | 72 条输出全部相同，CER 均为 22.47% |
| 72 条合成技术表达 | Whisper base → Qwen3-ASR | MER 22.38% → 5.11%，24 个文本组的配对变化 95% 区间为 −22.43 至 −12.21 个百分点。术语命中 28／81 → 67／81，解码 P95 从 192 到 618 ms |
| 137 条 ASCEND 真人混说 | Whisper base → Qwen3-ASR | MER 95.46% → 11.89%。Whisper base 个别录音重复输出抬高了 MER。这批录音来自 3 名说话人 |
| 同一批 137 条 ASCEND 真人混说 | Whisper Turbo → Qwen3-ASR | MER 22.46% → 11.89%，配对差 −10.57 个百分点。3 名说话人的结果作描述性对照。离线解码 P95 由 323 ms 增至 1,867 ms |
| 430 条公开与合成语音的历史同集配对 | Whisper Turbo → Qwen3-ASR | 其中 60 条合成混说、20 个文本组的 MER 为 50.91% → 6.88%，配对差 −44.02 个百分点，95% 区间 −138.26 至 +1.77 个百分点。430 条整体解码 P95 为 271 → 927 ms。混说收益的区间跨零，需结合真人样本判断 |

Whisper Turbo 与 Qwen3-ASR 在 200 条 ASCEND 测试留出上的 MER 为 18.45% → 11.80%，差值 −6.64 个百分点。两名说话人的 MER 分别为 21.78% → 15.42% 和 15.66% → 8.78%。同一批离线解码 P95 为 301 → 1,564 ms，两边均无执行错误。历史产物 `outputs/benchmark-v21/asr-held-out-ascend-v1/result/acceptance.json` 保留了旧判定。按现行门禁，两名说话人的数据只作描述性对照，ASR 验收判为证据不足。

ASR 多语料报告已用 Whisper base → Whisper Turbo 验证。72 条合成技术语音的 MER 为 22.38% → 6.69%，术语逐次命中为 28／81 → 64／81，离线解码 P95 为 239 → 244 ms。137 条 ASCEND 验证录音的 MER 为 95.46% → 22.46%，解码 P95 为 445 → 340 ms。两套语料单独给出差值和分组区间，报告见 `outputs/benchmark-v21/asr-multicorpus-base-turbo-v1/comparison.json`。

固定 TurnGRU 的 15 个系统用例中，有两种 128 维特征源进入同一适配器。四种配置均未正确处理「停下」，其余 14 例通过。软件首音使用 13 条可配对用例及能量代理尾点。

| ASR / TTS | 通过 | 术语命中 | 软件首音 P50 | 软件首音 P95 |
|---|---:|---:|---:|---:|
| Whisper base / Melo | 14／15 | 4／12 | 789 ms | 839 ms |
| Whisper base / Qwen3 | 14／15 | 4／12 | 7,808 ms | 9,658 ms |
| Whisper Turbo / Melo | 14／15 | 11／12 | 835 ms | 1,450 ms |
| Whisper Turbo / Qwen3 | 14／15 | 11／12 | 8,263 ms | 10,175 ms |

HumDial 的 15 个用例中，固定 Melo 时，两套 Whisper 配置均为 0／15。每套在 5 条停顿中都提前提交，在 5 条停止用例中均取消旧播报后又提交发言，5 条附和均误取消。5 条停顿用例的首音全部出现在官方尾点之前。软件回放的问题记录见 [B17](bugs.md)。

固定 TTS 回复集包含 12 条中文和中文技术混说文本。Melo 与 Qwen3 的平均首包分别为 619 ms、12,115 ms，平均 RTF 分别为 0.111、1.627。Seed 官方 Paraformer 评分的逐句平均 CER 为 15.71% → 8.57%，项目 Whisper Turbo 评分的 CER 为 19.19% → 9.34%。两种评分器的 CER 口径分别保留。两套合成音频已导出盲听包，未收集真人自然度分数。

扩展至 102 条后，Seed 官方 Paraformer 的逐句平均 CER 为 13.69% → 3.98%，配对差 −9.71 个百分点，95% 区间为 −12.12 至 −7.45 个百分点。项目技术回复、普通中文和绕口令的差值区间均低于零。重复词子集的区间为 −8.74 至 +0.92 个百分点。固定 Whisper Turbo 的语料 CER 为 37.79% → 15.31%。同一轮评测中平均首包从 661 ms 增至 13,729 ms，平均 RTF 从 0.115 增至 1.624。60 条分层样本已为三位听评者分别生成盲听包，真人听评分数待收集。

补测 28 条后，按经哈希核对的 102＋28 音频汇总完整 130 条。Seed 官方 Paraformer 的逐句平均 CER 为 14.96% → 5.12%，配对差 −9.84 个百分点（95% 区间 −11.96 至 −7.90）。其中 40 条项目回复为 18.98% → 9.07%。新增 28 条中，固定 Whisper Turbo 回转后的技术词命中为 28／75 → 53／75，误报 0 → 2。术语召回的配对提升为 33.33 个百分点（95% 区间 21.25–44.44）。

新增 28 条的首包 P50 为 0.86 → 42.64 秒，P95 为 5.98 → 111.39 秒，RTF P50 为 0.157 → 5.559。该批次经历任务暂停，相关读数按原批次保留。另在连续测试窗口依次复跑 encoder 缓存和 database 超时两条固定文本，首包 P50 为 1.57 → 31.58 秒，确认了慢下来的方向。可懂度配对涵盖全部 130 条。

180 条公开 Seed 留出已完成固定 Paraformer CPU 配对评分。Melo → Qwen3 的逐句平均 CER 为 11.82% → 3.70%，差值 −8.12 个百分点（95% 区间 −9.68 至 −6.66），达到 2 个百分点的预登记改善门槛。常规中文为 9.27% → 1.53%，绕口令为 20.03% → 6.66%，重复词为 13.81% → 9.45%。评分与候选合成重叠进行，同一 CPU 评分器最多并行三个候选批次，合并前逐条与锁定合成清单核对。该批次耗时读数含 CPU 评分并发负载。配对报告见 `data/eval_sets/tts/tts-held-out-seed-v1/seed-paired-cpu.json`。

冻结的 60 条技术留出已用 Melo 和 Qwen3 各合成一次。合成首包 P50 为 2.21 → 39.33 秒，P95 为 5.28 → 54.07 秒。固定 Seed Paraformer 的逐句平均 CER 为 21.18% → 12.48%，配对差 −8.70 个百分点（95% 区间 −12.09 至 −5.01）。数字与标识符子集的区间跨零，报告见 `data/eval_sets/tts/tts-held-out-technical-v1/seed-paired.json`。

同一轮技术留出的 60 个文本组对应首包 P50 差值 +37.12 秒（95% 区间 +26.01 至 +41.92），P95 差值 +48.78 秒（+45.99 至 +51.74）。RTF P50 为 0.362 → 2.750。10 条长技术解释的首包 P50 为 5.17 → 52.82 秒，RTF P50 为 0.361 → 2.705。由固定文本合成清单复算，报告见 `data/eval_sets/tts/tts-held-out-technical-v1/timing-paired.json`。本组与公开 Seed 并发评分批次分别计时。

独占复测预先选定模型结构、数字与长解释各 2 条，按 Melo → Qwen3、Qwen3 → Melo 运行四个独立进程。按 Melo → Qwen3 方向汇报，两轮首包 P50 分别为 2.51 → 47.18 秒和 1.08 → 29.49 秒。合并后 P50 为 2.13 → 44.94 秒，RTF P50 为 0.173 → 2.764。两种运行顺序均观察到候选延迟退化。12 次配对来自 6 个不同文本，区间按文本组计算。原始合成清单、功耗模式、轮次前后设备读数与配对结果见 `data/eval_sets/tts/runs/tts-isolated-timing-v1/`。

Pi 流式冒烟用同一条语音输入、Whisper Turbo 和 15 个文本增量，Melo 和 Qwen3 均完整播完 3 段。首个文本增量到首段软件可听音频为 0.82 → 11.19 秒，最长段间可听间隔为 0.29 → 24.42 秒。此处只有一个配对用例，报告见 `data/eval_sets/system/runs/tts-streamed-pi-v2/paired.json`。

`data/eval_sets/tts/tts-held-out-technical-v1/panel/listening/` 有 3 份匿名听评目录，每份 60 对音频、评分表和说明。组织者保留 `panel/key.json`。真人听评分数尚未收集。

配置入口用两条相同的合成技术问句验证。固定 Whisper base 与 Melo，只将正常判停超时由 420 ms 改为 600 ms。两组均通过 2／2，提交 P50 由 465 ms 增至 648 ms，软件首音 P50 由 752 ms 增至 937 ms。该结果验证配置与配对入口，停顿收益需单独测量。

在 40 条可控专项用例上，改为 600 ms 后，停顿误截断由 15／24 降至 9／24，改善出现在 470 和 520 ms 档。24 个停顿来自三个原录音。两边均有准时首音的 18 条可配对样本里，软件首音 P50 增加 156 ms。单独将 VAD 起点阈值由 0.50 降至 0.40，未改变漏检、误触发或通过计数。纯噪声及其前后静音合计 22.8 秒，两种阈值均零误触发。

Full-Duplex-Bench 英文 15 条双轮用例中，Whisper base 与 Whisper Turbo 固定 Melo 各通过 6 条。每套主动打断后接话 4／5，保留附和 2／5，忽略对旁人说话 0／5。5 个真打断都把已听前缀和未听内容交给了下一次 Pi 回复。两套都在同一条用例提前提交。对旁人说话的误提交已记录为 [B18](bugs.md)。

数字回声样例中，开启生产回声门控后纯回声 ERLE 为 18.10 dB。近端与远端 RMS 相当时，双讲的近端信号与误差比由 13.95 dB 降至 10.41 dB，显示抑制同时影响了近端语音。固定音频的测量当前限于数字回放。

用 ASCEND 验证集三名说话人的 15 条真人混说作为近端语音，配同数 Melo 合成回复重测。开启回声门控后，15 对的纯回声 ERLE 均改善，配对差中位数为 +16.93 dB。近端比远端低 20 dB 时，15 对近端信号与误差比均改善，中位数 +7.19 dB。双方同强度时，15 对均退化，中位数 −3.26 dB。报告 `outputs/benchmark-v21/digital-echo-ascend-15.json` 保留每对输入哈希和得分；同强度双讲问题见 [B21](bugs.md)。

18 条背景人声用例用 Whisper Turbo 和 Melo 完成回放。干净到目标声高 5 dB 的背景混合，六个配对文本的 MER 为 1.28% → 3.85%，区间差为 0.00 至 +5.41 个百分点，术语命中从 6／6 变为 5／6。六个仅背景人声的用例全部触发了正式提交，见 [B22](bugs.md)。逐例和配对报告分别位于 `data/eval_sets/system/runs/background-speech-pi-v1/report.json` 和 `paired-background.json`。

推测控制器的 10 个文本用例中，8 次启动了候选。3 次正确采纳，4 次在术语对调、型号变化或含否定的句子上误采纳，1 次正确丢弃。问题已记录为 [B19](bugs.md)。

扩大到 60 个文本对后，控制器启动 52 次，正确采纳 11 次。39 个应丢弃的候选中误采纳 14 个，13 个应采纳的候选中漏采纳 2 个。新增的 8 个顺序或方向对调用例全部误采纳。8 个应跳过的用例全部跳过，草稿缓冲与候选隔离断言均通过。这是固定文本控制器测试。

推测生成另封存 100 条 partial/final 验收用例，保存在 `data/eval_sets/system/speculative-holdout-v1/`。25 个意图各包含等价表达、意图纠正、撤回和低置信度四种情况，分别预期采纳、丢弃、丢弃和跳过。验收统计按 25 个意图分组。级联收益仍需接通真实 Pi 路径后测量。

选定推测控制器后，登记 `packages/interaction/speculative.ts` 的 SHA-256。验收命令核对控制器、留出数据和原工程清单的哈希，并记录逐条结果、意图组数、误采纳、漏采纳和隔离失败。当前 100 条继续封存。

```powershell
$holdout = 'data/eval_sets/system/speculative-holdout-v1'
# 选定候选时保存控制器哈希。
(Get-FileHash -LiteralPath 'packages/interaction/speculative.ts').Hash.ToLowerInvariant() | Set-Content "$holdout/controller.sha256"
# 验收时读取已登记的哈希。
$controllerSha = (Get-Content "$holdout/controller.sha256" -Raw).Trim()
node node_modules/vite-node/vite-node.mjs --config vitest.config.ts evaluation/end_to_end/speculative_replay.ts "$holdout/result.json" --held-out "$holdout/provenance.json" $controllerSha
```

5 个合成中文连续会话中，Whisper Turbo 和 Qwen3-ASR 固定 Melo 均通过 15／21 轮及 1／5 会话，6 个失败回合一致。两套都完整交接了 6 次主动打断时的回复前缀。混说 MER 为 6.40% → 8.14%，术语命中为 13／18 → 11／18。14 条可配对的准时首音 P50 为 938 → 2,163 ms，差值约 1,225 ms。

扩展到 12 个会话、56 轮后，固定 Melo 的两套 ASR 均通过 37／56 轮、1／12 会话，两边的 19 个失败回合一致。6 次附和均误取消，6 个纯停令中各有 5 个在停播后继续提交，见 [B17 和 B20](bugs.md)。Whisper Turbo → Qwen3-ASR 的混说 MER 从 7.16% 升至 11.37%，术语命中从 44／55 降至 37／55。34 个共同有准时首音的可配对回合中，软件首音 P50 增加 1,615 ms，95% 区间为 1,130–1,916 ms，P95 增加 3,237 ms。每套配置都只为每个会话初始化一次。此轮固定回复下未观察到交互通过率收益，转写和软件首音均退化。

区分填充语和内容句后，固定 Whisper base 和 Melo 重跑 15 个默认用例，前后均通过 14 例，失败项一致。13 个可配对回复的任意首音 P50 变化为 +33 ms（95% 区间 −45 至 +44 ms）。新报告中任意首音 P50 为 784 ms，内容句首音 P50 为 2,423 ms。取同一清单的前 3 条，Melo 与 Qwen3-TTS 的内容句首音 P50 分别为 2,438 和 10,442 ms。3 条结果用于核对测量在两种引擎均能采到，正式时延比较需更大的配对样本。

判停工程复查使用 3 个原始停顿录音。600 ms 的误截断下降 25 个百分点，软件首音 P50 的增量 95% 配对区间为 138–188 ms，超过复查采用的 100 ms 上限。2×2 历史报告的首音 P50/P95 筛选共同覆盖 13 条用例，两个 Melo 组合均保留。这个筛选范围为软件延迟，合成质量和真机门禁另评。

70 例晋级集固定 Whisper Turbo 和 Melo，将正常判停等待从 420 ms 改为 600 ms，整体通过数为 40 → 45。修复的五例为三条 ASCEND 正常结束和两条技术问答，未观察到新增失败。10 条 HumDial 句中停顿仍有 9 条提前提交，两种配置的失败项相同。23 条共同可测的准时内容首音中，能量代理组的 P50 增加 159 ms（95% 区间 90–217 ms），P95 增加 156 ms（95% 区间 −3 至 171 ms）。预先指定的主目标为减少句中误截断，本轮按该目标的晋级判定为证据不足。两轮均为软件回放，每轮约 14 分钟。

从同一批 70 例存档复算，使用数据源尾点的应答事件中，EOT 召回为 15／16 → 16／16，误提交为 26 → 23 次，EOT F1 为 0.526 → 0.582。该来源下，两种配置的句中误截断均为 9／10，附和误取消均为 7／8。软件打断成功均为 6 例，可确认旧回复重叠的分母分别是 10 和 11。报告见 `outputs/benchmark-v21/system-70-eot-interaction-v1/comparison.json`。

集成复跑沿用相同的 15 条输入、Whisper base、Melo 和运行配置。两次均通过 14／15，均只有 `weak_interrupt` 失败，后端错误为 0。共同可配对的 13 条内容首音 P50 为 2,423 → 2,489 ms，差值 +66 ms（95% 区间 +47 至 +171 ms）。两次为不同时段的跨版本运行，复跑额外启用了 WDDM 资源采集；这组数据只说明观察到的差值。报告位于 `outputs/benchmark-v21/integration-pi-final-paired/comparison.json`。完整项目测试同期通过 75 项 Python 和 27 项 TypeScript 测试。

这些读数用于项目回归和候选筛选。真人独立验收尚未运行。

校准过的硬件采集可用 `python -m evaluation.end_to_end.score_loopback --manifest <manifest.jsonl> --out <result.json>` 计分。清单每项记录 `id`、`audio`、`sha256`、`device`、`calibration_id`、`channel_offset_ms`、`playback_channel`、`threshold_dbfs`、`event`（`response` 或 `stop`）、`user_anchor_sample` 和 `window_start_sample` / `window_end_sample`。录音应含同一时钟下的用户轨和独立播放轨。打断窗口只包含待停的旧回复，默认要求末尾能确认 200 ms 静音。物理设备可用数据与校准仍待实采。

正式记录前，把同一个短脉冲同时送入两个录音通道，单独测测量链自己的偏移。校准信号绕过被测语音系统的扬声器和耳机路径。用 `--calibration-manifest` 读取含 `id`、`device`、`calibration_id`、`audio`、`sha256`、`playback_channel` 和脉冲窗口采样点的 JSONL，输出通道偏移与各标记的离散程度。正式捕获用 `--calibration <校准产物>` 按设备、通道和采样率匹配，自动应用偏移，按设备汇报可听响应和停止的 P50/P95 与失败数。

含五个扫频脉冲的参考 WAV、接线和标记说明保存在 `data/eval_sets/hardware/calibration-kit/`。实际校准按录音文件上的采样点标注。

采集时先用 `python -m sounddevice` 确认实际双通道输入的编号，把它填入 `$inputIndex`。以下命令录制双声道 PCM16 WAV，并保存设备、采样率、帧数和 SHA-256。窗口与语音锚点按录音采样点填写。遇到输入溢出时，本次采集不产生可用的 WAV 或清单记录。

```powershell
& $py -m evaluation.end_to_end.capture_loopback --input-device $inputIndex --duration 8 --out 'data/eval_sets/hardware/calibration-take'
```

本机用 WASAPI 的 VB-Audio 虚拟音频线录下 8 秒、48 kHz 双声道，评分器在五个脉冲上恢复了预设的 3.00 ms 通道偏差。采集和校准验证产物位于 `data/eval_sets/hardware/loopback-virtual-cable-capture-v1/`。扬声器、耳机和外接录音装置的物理校准仍待采集。

真机对照需要基线和候选分别录一份。两份清单的 `id`、`device`、`event`、`session_id` 和 `input_sha256` 对应同一个冻结任务，采样率、播放声道、静音阈值和停声确认时长保持一致。先独立评分，再用 `--compare <基线评分> <候选评分>` 配对。统计按设备和事件分开，以会话为组重采样，区间纳入两侧的校准不确定度。超出测量误差的提前回复或提前停声记为失败，时延差只使用双方均成功的配对。

真机门禁可与 Pi 软件评测使用同一份冻结策略。在 `hardware` 中按设备名及 `response` / `stop` 声明 `source_sample_ids`、`minimum_sessions`、`max_candidate_failures` 和 `max_p95_regression_ms`。如果该事件是主要优化目标，另填 `minimum_p95_gain_ms`，要求整个配对区间达到该改善幅度。采集记录还要填 `source_sample_id`、`side`（`baseline` 或 `candidate`）、`configuration` 和 `acceptance_lock_sha256`。正式对照检查录音来源、配置、预登记任务与锁。缺少设备、任务或足够会话时判为证据不足。输出的 `hardware_decision` 对应该设备和事件所声明的真机门槛。

```powershell
& $py -m evaluation.end_to_end.score_loopback --calibration-manifest 'data/eval_sets/hardware/markers.jsonl' --out 'outputs/device/calibration.json'
& $py -m evaluation.end_to_end.score_loopback --manifest 'data/eval_sets/hardware/captures.jsonl' --calibration 'outputs/device/calibration.json' --out 'outputs/device/result.json'
& $py -m evaluation.end_to_end.score_loopback --compare 'outputs/device/before.json' 'outputs/device/after.json' --acceptance-lock 'outputs/acceptance/lock.json' --reviewed 'data/eval_sets/system/acceptance/manifest.jsonl' --policy 'outputs/acceptance/policy.json' --out 'outputs/device/paired.json'
& $py -m evaluation.end_to_end.run_pi_replay --asr whisper_turbo --tts melo --soak-seconds 600 --out 'data/eval_sets/system/runs/stability-smoke'
```

软件稳定性入口在同一 Pi 会话循环回放普通问答，到达目标时长后完成当前回合再结束。报告记录开头和末尾三分之一回合的首音分布、通过数、输入抖动、PyTorch 显存峰值、可读取时的进程内存与设备显存。此入口使用软件播放，实际设备欠载另用真机采集验证。

固定 Whisper Turbo 和 Melo 的软件冒烟持续 610.9 秒，51／51 轮通过，后端错误 0。软件首音 P50 为 996 ms，P95 为 1,626 ms。前后各 17 轮的 P50 为 996 → 994 ms，P95 为 1,571 → 1,610 ms。PyTorch 已分配显存峰值为 1,721 MiB，设备用量观测峰值为 3,088 MiB，后端进程 RSS 为 3,578 → 3,587 MiB。正式 3 次 30 分钟硬件验收待采集。

正式长时稳定性在冻结策略中声明 `stability`。`input_device_name` 使用 `capture.json` 记录的两通道输入名称，`minimum_active_callbacks` 按固定对话负载预先设定，`max_underflows` 约束设备回调报告的欠载。以下为策略示例。

```json
{
  "stability": {
    "minimum_runs": 3,
    "minimum_seconds": 1800,
    "minimum_active_callbacks": 18000,
    "max_underflows": 0,
    "input_device_name": "实际使用的双通道采集设备"
  }
}
```

每次实验独立启动后端，确认冻结候选模型已就绪后保存 `/health`，完成双通道采集后再保存一次。`stability.jsonl` 每行填写 `id`、相对于清单的 `capture`（`capture.json` 路径）、`capture_sha256`、`acceptance_lock_sha256`，以及两份完整的 `before_health` 和 `after_health`。评分器拒绝软件回放、重用后端或重复录音，按真实 WAV 帧数判定持续时间。PortAudio 欠载和回复内容延迟分别由稳定性入口和真机窗口评分入口报告。

```powershell
& $py -m evaluation.end_to_end.score_stability --manifest 'data/eval_sets/hardware/stability.jsonl' --acceptance-lock 'outputs/acceptance/lock.json' --policy 'outputs/acceptance/policy.json' --out 'outputs/device/stability-result.json'
```

Windows 显存采样已在 RTX 5070 Laptop（驱动 591.86）验证。64 MiB 的已知 CUDA 分配使当前进程的专用显存读数增加 64 MiB。固定 Whisper Turbo 和 Melo，关闭／开启采样均通过 5／5，内容首音 P50 差值为 +0.4 ms（95% 区间 −87 至 +92 ms），单次采集耗时 P95 为 1.49 ms。固定 Melo，在相同 5 例上从 Whisper base 切到 Whisper Turbo，专用显存观测峰值为 357.52 → 2,063.54 MiB，共享 GPU 内存均为 78 MiB。两种配置分别记录 84 和 85 次有效读数。

### 13.3 本地报告索引与验收缺口

独立报告的相对路径以 `outputs/benchmark-v21/` 为根。随音频归档的报告使用下表中的仓库相对路径。晋级结论沿用第 11 节，复算时从对应报告读取逐样本结果和运行配置。

| 评测对象 | 用于当前判断的本地报告 | 正式验收还需的证据 |
|---|---|---|
| ASR | `asr-held-out-ascend-v1/result/acceptance.json`、`asr-turbo-vs-qwen3-ascend-validation/`、`asr-ab/ascend-test-200-audit.json` | 200 条 ASCEND 提供两名说话人的描述性对照。正式验收需要足够独立说话人的真人技术语音及系统验收。 |
| TTS | `tts-seed-expanded-130/paired.json`、`data/eval_sets/tts/tts-held-out-technical-v1/seed-paired.json`、`data/eval_sets/tts/tts-held-out-technical-v1/timing-paired.json`、`data/eval_sets/tts/runs/tts-isolated-timing-v1/paired.json`、`data/eval_sets/system/runs/tts-streamed-pi-v2/paired.json`、`data/eval_sets/tts/tts-held-out-seed-v1/seed-paired-cpu.json` | 独立技术听评表。发音和自然度由听评者评定。 |
| 判停与句中停顿 | `data/eval_sets/system/runs/system-70-eot-ab/paired/comparison.json` | 用人工复核尾点的独立语音重跑；晋级主目标仍缺改善证据。 |
| 打断、附和、多轮及组合 | `data/eval_sets/system/runs/humdial-system-ab/comparison.json`、`data/eval_sets/system/runs/conversation-system-ab-12/comparison.json`、`data/eval_sets/system/runs/combination-realtime-v2/comparison.json` | 20 组独立真人会话和实际播放停声证据。现有两套 ASR 在 56 轮均有 19 个失败。 |
| 噪声、回声与双讲 | `digital-echo-ascend-15.json` | 按测量链校准采集物理回环和双讲；记录扬声器与耳机条件。 |
| 推测生成 | `speculative-controller-v2-60.json` | 接通真实 Pi 推测路径后测误采纳、撤销、端到端收益和额外推理量。 |
| 资源与稳定性 | `data/eval_sets/system/runs/wddm-gpu-v1/model-pair/comparison.json`、`data/eval_sets/system/runs/soak-10min/report.json` | 在指定硬件上完成三次独立的 30 分钟验收并记录设备欠载。 |

## 14. 评测边界

- 短期交付以语音组件和固定对话行为为主。动态多轮 Agent 任务框架待静态回放稳定后评估。
- 按项目目标预注册主指标和关键副作用。小型回归集优先报告失败分母和配对差值。
- 公开许可、可用说话人及实际评分器版本在接入时记录。正式数据优先留出真人技术说话人、会话和任务。
- 已核对 GitHub `development@e49ee87`、本地样本清单和历史结果。真实设备停声、CUDA 系统内存回退设置与 TensorRT 完整系统链路仍待验证。
