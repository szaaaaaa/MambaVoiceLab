# VoiceAgent 项目持久化协作规范

本文件为 `d:\voice-agent` 的项目级持久化记忆，所有新会话与协作 Agent（Antigravity / Codex / Pi）在改动代码、做实验或记录问题时均须遵守以下规范。

---

## 1. 每次改动必须先定位模块，再做改前/改后评测

禁止“只改代码、凭感觉说变好了”。每次功能或算法改动交付前，必须按以下三步闭环：

1. **先定位受影响模块**：明确列出本次改动命中了下表中的哪几个模块（未命中的模块不虚报）。
2. **再跑对应评测做前后对比**：运行对应评测脚本，给出**改前基线 vs 改后实测**的量化数值与差值。
3. **如实给出结论**：明确标注“有提升 / 持平 / 退化”，若引入其他模块退化（如显存上涨、误打断升高）须直接标出。

### 模块与仓库评测入口映射

ASR 离线 A/B 和 Pi 软件实时回放可通过 `python -m evaluation.runner` 执行。运行命令和数据标注见 [Benchmark v2.1](docs/live/VoiceAgent_Benchmark_v2.md)。能量代理尾点与软件播放的延迟用于工程回归，发布验收使用经过人工复核的尾点和所需的设备测量。

| 模块 | 对应评测入口 | 核心对比指标 |
| :--- | :--- | :--- |
| **音频预处理 / VAD** | `evaluation/end_to_end/run_pi_replay.py` 的可控专项集、`evaluation/interruption/echo_benchmark.py` | 漏检、误触发、输入起止点偏差、数字回声 ERLE 和双讲误差 |
| **ASR** | `evaluation/asr/metrics.py` | WER / CER、技术词召回率、ASR RTF |
| **TTS** | `evaluation/tts/metrics.py` | 首包延迟 TTFA、TTS RTF、回环 CER、音色相似度 / MOS |
| **Turn-taking** | `evaluation/turn_taking/metrics.py` | EOT F1 / Recall、判停延迟 |
| **Pause Handling** | `evaluation/turn_taking/metrics.py` | 句中停顿误截断率（False Cutoff Rate） |
| **Barge-in**（响应 + 抗误触） | `evaluation/interruption/metrics.py` | 打断召回率、停止延迟 P95、误打断率 / 回声抑制 ERLE |
| **Backchannel** | `evaluation/interruption/metrics.py` | 附和误取消率（Backchannel False-Cancel Rate） |
| **Speculative Generation** | `evaluation/end_to_end/speculative_replay.ts` | 控制器命中与错误采纳，系统收益待真实链路接入后测量 |
| **端到端** | `evaluation/end_to_end/run_pi_replay.py`、真机 `capture_loopback.py` 和 `score_loopback.py` | 尾音到软件首音及真实设备可听延迟，分别报告 P50 / P95 |
| **资源** | `evaluation/end_to_end/run_gpu_benchmark.py` | 峰值显存 VRAM（MB）、总 RTF、单步推理耗时 |

---

## 2. 问题记录规范（`docs/live/bugs.md`）

后续排查出新问题时，统一追加到 `docs/live/bugs.md`：
- **正文**：按语音流水线环节归类（音频采集与播放 / 语音识别 ASR / 语音合成 TTS / 回声消除 / 轮次控制与交互状态管理），每条必须标注发现/记录日期（`YYYY-MM-DD`，格式如 `**B16**（2026-12-01）｜...`），并仅用**一句话通顺自然地描述现象**，不堆砌技术名词。
- **附录**：文末附录表格同步记录对应**日期**、代码路径、技术根因与修复方案供查阅。

## 3. 数据目录规范

仓库内落盘的项目数据一律按 [data/README.md](data/README.md) 分类存入 `data/`。自采录音和标注进 `data/recordings/`，公开语料归档进 `data/raw/`，处理后的训练数据进 `data/processed/`，划分清单进 `data/splits/`，Benchmark 语料和音频进 `data/eval_sets/`。实验报告、指标和日志进 `outputs/`。

## 4. 产品与研究并行，分别维护，先记再继续

每次接续先读[产品计划](docs/live/product/PRODUCT_PLAN.md#当前版本与下一步)和[研究计划](docs/live/research/EXPERIMENT_PLAN.md#当前决定与接续位置)。开工前分别写明本次涉及的版本或实验、目标和验收依据。两条主线各自排期、各自验收，允许同时推进。新想法先记为候选，不能自动替换任何一线的当前任务。

- **产品**由本次负责人在实现、实机核验、安装交付、收到反馈、失败、回退或中断时，立即更新[产品版本记录和产品计划](docs/live/product/PRODUCT_PLAN.md#维护规则)。分别标明已实现、已实测、已安装和用户反馈，写清证据、未测项、阻塞与下一步。不能用测试通过代替真实使用结果。
- **研究**按下方分段复盘要求更新实验页和研究计划。产品体验不能证明算法收益，实验通过也不能标为产品已交付。
- **跨线变更**在同一工作段内更新双方受影响的计划和详情，互链版本、实验号与证据，分别说明影响和决定。单线变更只更新所属记录，交接前核对另一线并说明是否受影响。完成记录后再进入下一段，不等到提交或发版时补写。

自然对话和电脑操作研究均按[实验规范](docs/live/research/EXPERIMENT_PROTOCOL.md#分段复盘)执行。每完成一项对照、消融或复核，包括失败和中止，立即在对应实验页对照原定架构、阶段及冻结方案，写清**完成了什么、发现了什么、计划是否调整、具体调整了什么**。无调整也要明写。同步更新[研究计划](docs/live/research/EXPERIMENT_PLAN.md#当前决定与接续位置)的进度与下一步。有调整时追加决策记录，说明证据、前后差异、影响与恢复条件，保留原方案。完成这些更新后再开始下一部分。

## 5. 私有代码隔离

用户指定仅限本机的私有音频处理代码及相关适配脚本、配置和运行记录必须留在 Git 工作区外，禁止上传 GitHub，包括私有仓库、PR、Issue 和附件。不得通过改名、复制、软链接或打包引入。本机排除规则见 `.git/info/exclude`，只作为补充。项目文档只记录脱敏的公开语料结论。
