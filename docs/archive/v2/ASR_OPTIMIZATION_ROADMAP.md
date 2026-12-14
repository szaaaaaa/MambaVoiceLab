# ASR 优化实验路线图与执行记录

> 历史记录，保留原版本的设计与结论。当前架构和复现入口见[文档索引](../../README.md)。

本批用**公开数据集**监督微调 SenseVoice-Small，首轮采用 ASCEND。用 ASCEND 官方验证集选择候选权重，冻结候选后，用**包含本人直录语音的 VoiceAgent Benchmark**评估。主指标是本人中文技术混说的 MER，同时检查通用中文、英文、短指令和 CPU ONNX 延迟。用同配置的原始 SenseVoice（S0）和微调 SenseVoice（S1）归因微调收益，固定原始权重的 Qwen3-ASR-0.6B 和 X-ASR 用作部署参照。

**2026-12-07 进展。** 45 分钟 ASCEND Pilot 和约两小时训练集的本机学习率 A/B 均已完成。两小时对照中，`2e-5` 的入选权重让本人混说 MER 从 9.62% 降至 9.44%，净少 2 个错误，低于继续投入门槛，部署保留原版。实测数据见第 6 节。[Benchmark v2.1](../../live/VoiceAgent_Benchmark_v2.md)

## 1. 从哪些证据开始

2026-12-05 本机用同一技术集跑完三个引擎。72 段音频来自 24 个文本、每个文本 3 个合成音色。每句指定一个目标词，全套参考文本另有 81 次术语出现。两种计数回答不同问题。

| 历史配置 | MER ↓ | 指定目标词命中 ↑ | 全部术语逐次命中 ↑ | 解码失败 |
|---|---:|---:|---:|---:|
| SenseVoice-Small，CPU ONNX | 9.00% | 34/72 | 36/81 | 0/72 |
| Qwen3-ASR-0.6B，CUDA | 5.11% | 58/72 | 67/81 | 0/72 |
| X-ASR，CPU 流式引擎，整句输入 | 5.84% | 59/72 | 68/81 | 0/72 |

按 24 个文本做配对重采样，Qwen 相对 SenseVoice 的 MER 差值为 −3.89 个百分点（95% 区间 −6.30 至 −1.81）。SenseVoice 对 `database` 命中 3/18，对 `transformer` 命中 14/15，适合在真人诊断中分别作为薄弱词和保持项。该集合没有无术语负例；测误报还需另采。历史调度存在并行任务，P95、RTF 和资源预算在隔离进程内重测。逐条 JSON 位于本机 `outputs/voice-benchmark-11-2026-12-05/` 下的 `asr-sensevoice.json`、`asr-qwen3_asr.json` 和 `asr-x_asr.json`。

| 可复用证据 | 用途与限制 |
|---|---|
| 430 条混合集 | 300 条通用合成已包含在内，公开真人另有 AISHELL-1 50 条、WenetSpeech 50 条、LibriSpeech 30 条。SenseVoice 历史子集 CER/CER/WER 分别为 6.61% / 7.60% / 5.80%，Qwen 为 2.81% / 4.79% / 4.46%。与上表 72 条合计 502 个不同音频哈希，全部留作工程回归。[430 条报告](../../experiments/2026-12-02-public-asr-benchmark.md) |
| ASCEND 自然混说 | 官方训练和验证分片分别用于微调和选模。历史 200 条测试留出仅覆盖 2 名说话人，用于外部描述性比较。[v2.1 实测报告索引](../../live/VoiceAgent_Benchmark_v2.md#133-本地报告索引与验收缺口) |
| 本人直录 | 8 个会话，74 条中英混说测 MER，26 条纯中文测 CER。候选固定后作配对评测。清单保存在本地 `data/eval_sets/asr/personal-regression/manifest.jsonl`。 |
| 70 例 Pi 软件回放 | 历史通过数为 35/70 → 40/70。同批同时换了 ASR、判停与打断策略，只能评价组合。B20 记录了纯停令识别正确后仍被提交给助手的情况，须独立检查控制器行为。[问题记录](../../live/bugs.md) |

仓库核对基于 `development@b2d9c9e` 及当日本地未提交改动。X-ASR 和部分回放配置来自本地工作树。三份 12 月 5 日报告记载的提交为 `f9976af`，ASR 源文件哈希以 `9324b575` 开头；12 月 6 日核对的本机源文件以 `3053c748` 开头。后续 Run 同时记录提交、工作树改动与实际文件哈希。`outputs/` 存放本机产物，换机复现需准备相同清单、音频和权重。

## 2. 实验顺序与继续条件

| 编号 | 操作 | 交付物与继续条件 |
|---|---|---|
| ASR-000　冻结部署基线 | 核对当前发布包，隔离复跑 S0；固定同一组 PCM、边界、语言、ITN、线程、精度和评分器 | 逐条输出、模型与清单哈希、热运行 P50/P95 和 RTF。原始 FP32 单条已复现，整套本批基线待冻结。 |
| ASR-001　本人直录评测 | 冻结候选并通过 ASR-004 后，用同一份本人直录清单运行 S0 与 S1。可用固定 Qwen（Q0）和 X-ASR（X0）提供部署参照 | 报告本人 MER、纯中文 CER、各会话差值和逐条错例。结合公开通用回归指标及延迟，判断是否扩大训练。 |
| ASR-002　训练及导出小跑 | 用 FunASR 官方配方加载可训练的 SenseVoice 原版权重，从 ASCEND 官方 `train` 选 8–16 条审核样本跑 5–20 步。在独立目录导出原版与小跑版 | 核对真实梯度、预期参数变化和冻结参数。新进程回载、恢复训练、记录峰值内存，再用项目 Sherpa 后端解码。现有 LoRA smoke 训练的是替代网络，项目虚拟环境尚缺 `funasr`。[现有脚手架](../../../training/asr/run_lora_autodl.py) |
| ASR-003　领域 Pilot | 小跑通过后，从 ASCEND 官方 `train` 抽取 30–60 分钟中文为主的混说训练 S1。先冻结 encoder，更新查询嵌入及 CTC 输出参数，学习率从 `2e-5` 起步，初始预算 3–5 epoch | 保存可训练参数清单、训练曲线与候选全表。按官方 `validation` 的解码 MER 选择候选，检查通用中文、英文和命令。入选 checkpoint 先完成 ASR-004，再进行 ASR-001。 |
| ASR-004　每个候选的导出一致性 | 用同一导出工具、tokenizer、声学特征与语言设置，分别比较每个 checkpoint 的 PyTorch 和未量化 CPU ONNX | 逐条列出分歧；20 条预选技术词/控制命令检查集要求零新增确定性错误，完整冻结回归集 MER/CER/WER 导出差值绝对值暂定 ≤0.1 个百分点。发布包与自导出原版有差异时单独登记，用同流程自导出原版作 S0。 |
| ASR-005　部署优化 | 仅对有收益的 S1 逐项测线程数、常驻或 INT8，每次只改一项，记作 S2 | 同一 checkpoint 比较质量、P95、RTF 和 RSS。暂定量化后 MER 最多增加 0.5 个百分点，关键命令无新增确定性错误，且 P95 或 RSS 至少一项可复现改善。 |
| ASR-006　系统回归与独立验收 | 每个通过组件检查的候选立即做固定 Pi 回放。冻结最终候选后只运行一次封存集；发布级可听结论另做设备回环和稳定性检查 | 分别交付组件差值、软件首音/停播与设备实测。本人跨会话和跨说话人分别出结论。若根据封存结果继续调参，该套数据转为回归集，下一候选另采留出。 |

部分参数训练采用上游方案。首轮固定 seed，关闭增强；验证 MER 停滞且通用检查通过时，可单独试解冻少量后层或加入来自独立训练来源的通用语音。仅对值得保留的配置用 3 个 seed 复核。训练显存以实测 allocated、reserved 和设备峰值登记，Qwen 的推理显存不能用于推算训练容量。[FunASR 训练指南](https://github.com/modelscope/FunASR/blob/main/examples/industrial_data_pretraining/sense_voice/CONTINUAL_FINETUNING.md) · [Sherpa 导出入口](https://k2-fsa.github.io/sherpa/onnx/sense-voice/export.html)

## 3. 录音、切分与评分

- **公开训练与验证。** ASCEND 官方 `train` 有 9,869 条，约 8.78 小时。按仓库规则筛得 1,949 条中文为主的混说，约 2.68 小时，覆盖 18 名说话人。首轮抽取 30–60 分钟并尽量覆盖不同说话人。官方 `validation` 保持独立，用于选模。训练清单记录官方 revision、样本、说话人、音频哈希和总时长，并与评测清单查重。公开分片保存在本地 `data/raw/ascend/`。[ASCEND 数据卡](https://huggingface.co/datasets/CAiRE/ASCEND)
- **本人录音只用于 Benchmark。** 100 条评测快照及其原始 `train` 名称的导出都排除在训练、选模和调参清单之外。冻结候选后读取本人评测结果。若按本批错例修改训练方案，下一版候选用新录的会话和表达独立确认。同一源音频、裁剪、增强和改写的关联保留在清单中。
- **保留可追溯的标注。** 留存样本 ID、原始音频及哈希、人工逐字转写、说话人、会话、文本组、设备、语言、来源与 split，有增强时登记 parent。逐次标出术语、位置及负例。Pi 录音另标行动意图、真实尾音和播放上下文，训练侧用官方 `sensevoice2jsonl` 生成标签和长度；自动语言/情感/事件标签记作伪标签。原始录音归入 `data/recordings/`，训练语料、划分清单及回归集按[数据存放约定](../../../data/README.md)分类，权重归入 `models/`。
- **个人开发集评分入口。** [数据采集约定](../../live/VoiceAgent_Benchmark_v2.md#7-数据采集与代表性)适用于人工复核的 16 kHz 单声道 PCM 清单。ASR 回归直接读取 `regression` 导出目录，保留 `session_id`、`text_group_id` 和 `terms`，按会话聚类，分别统计混说、纯中文和纯英文。纯停令的意图评分仍走 Pi 回放。正式组件验收使用独立的锁与样本选择规则。[验收样本选择](../../../evaluation/acceptance.py)

**唯一主指标为本人技术混说 MER。** 每个汉字和英文词分别作为一个单位，按总编辑数除以总参考单位数计分。按独立会话成组配对重采样，每次重算总体 MER 和 S1−S0 的差值。报告术语逐次召回、无术语负例误报、纯中文 CER、纯英文 WER、短命令文本与意图正确率，以及失败数。异常、空转写、超时、无 final 均保留在分母中。若要分析繁简体，要先保存生产归一化前的原始输出。`TER_tech` 待实现术语级替换、删除、插入对齐并验证后另报。[现有混合评分器](../../../evaluation/asr/mixed_metrics.py) · [ASR 验收判定](../../../evaluation/runner.py)

**两类结论有各自的独立单位。** 当前个人会话模式可用于系统审计和回放；自录 ASR 的正式组件验收锁只接受 `cross-speaker`，按说话人评分。个人验收需补按会话锁定和评分，并以独立会话验证。现有自动区间至少需 10 个独立组；计划中的 6–8 名说话人仅能用于探索。正式样本量由 Pilot 的配对分歧和组间方差估算。即使 60 个独立机会均无新增故障，单侧 95% 二项上界仍约 4.87%；打断、误截断与附和分开后可用分母更小。[组数下限](../../../evaluation/__init__.py) · [仓库统计约定](../../live/VoiceAgent_Benchmark_v2.md)

## 4. 运行条件与验收口径

1. **固定两侧实际加载的文件。** `VOICE_AGENT_SENSEVOICE_DIR` 和显式 `model_ref` 已能选择目录。当前统一 Runner 只给两侧传引擎名，且目录无效或首选精度文件缺失时，加载器可能改用默认目录或另一精度。S0/S1 工程对照用两个独立进程，分别指定目录并核验实际加载路径、ONNX 与 tokens 的 SHA-256、语言、ITN、线程、provider 和精度。核验不符则该轮无效。正式比较前让验收锁绑定**两侧各自的**文件身份。12 月 6 日单条复现所用 FP32 图哈希前缀为 `977016bd9c79`，tokens 为 `f449eb28dc56`；该哈希仅对应当日文件。[加载器](../../../inference/asr/nemotron_streaming.py) · [统一 Runner](../../../evaluation/runner.py)
2. **冻结阈值。** Pilot 继续投入要求本人 MER 的点估计下降至少 2 个百分点，收益出现在多个会话，通用质量和延迟也在预算内。现有 8 个会话可用于 Pilot 判断。正式领域改善要求候选减基线的 MER 差值配对 95% 区间上界 ≤−2 个百分点。通用中文 CER 和英文 WER 分别要求退化上界 ≤+1 个百分点，关键停令零新增确定性错误。术语命中、误报和 TER 的缺失值单独登记。区间跨过约定边界时记“证据不足”。“持平”需满足预注册等效区间。正式策略在查看留出结果前冻结。
3. **固定系统行为条件。** 同一前端/VAD、判停与 Turn Adapter、Pi 版本、打断模式、TTS、回复文本和播放设备配置，只换 ASR 权重。记录识别文本、是否取消播放、是否误提交纯停令。误截断、附和误取消率增加及打断成功率下降的预算各为 1 个百分点。小规模回归逐项报修复数、新增错误数和机会数，不能据此宣称正式通过。
4. **区分三种时延。** 离线计整句热推理 P50/P95 和 RTF。实时回放按人工尾音测到完整 final 的 TTFS、到软件有效首音的延迟及停播，单报失败和共同成功的分母。设备可听首音/停声用经校准的回环测量。整句 P95 与 TTFS P95 的拟议退化预算同时满足 ≤10% 和 ≤100 ms，有效首音和实际停止 P95 最多增加 100 ms。系统峰值显存增量预算沿用 v2.1 的 256 MB，报告若用 MiB，先换算到同一单位；记录进程 RSS、CPU、GPU 设备与 allocator 峰值、OOM、回退及欠载。CPU/RSS 绝对预算在隔离基线后冻结。正式稳定性按 3 次独立 30 分钟运行。[Pi 回放](../../../evaluation/end_to_end/run_pi_replay.py) · [回环评分](../../../evaluation/end_to_end/score_loopback.py) · [稳定性评分](../../../evaluation/end_to_end/score_stability.py)

## 5. 现在可以运行的命令

在仓库根目录打开 PowerShell。以下命令复用现有入口；`$run` 每次指向新目录。第一条对照只重算已有逐条报告，适合核对第 1 节；第二条对照才会加载原始模型重新推理，需要本机已缓存语料和权重。

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'outputs/asr-route/' + (Get-Date -Format 'yyyyMMdd-HHmmssfff')
$archive = 'outputs/voice-benchmark-11-2026-12-05'

& $py -m evaluation.runner --mode compare --suite asr --baseline "$archive/asr-sensevoice.json" --candidate "$archive/asr-qwen3_asr.json" --out "$run/archive-s0-q0"

& $py -m evaluation.runner --mode component --suite asr --baseline sensevoice --candidate qwen3_asr --corpus data/eval_sets/asr/qwen3-asr-technical-v1 --corpus data/eval_sets/asr/qwen3-asr-public-v2 --out "$run/component-s0-q0"
```

个人录音按 [数据采集约定](../../live/VoiceAgent_Benchmark_v2.md#7-数据采集与代表性)校对。需要重叠讲话等 Pi 专项时，用下方采集表填写 `annotations.tsv`，并提供对应的上下文音频。Pilot 模板产出开发回归数据。

```powershell
$batch = Get-Date -Format 'yyyyMMdd-HHmmssfff'
$kit = "data/recordings/asr-pilot-$batch"
& $py -m evaluation.end_to_end.import_recordings kit --suite pilot --out $kit
# 完成录音和标注后执行下一行
& $py -m evaluation.end_to_end.import_recordings import --annotations "$kit/annotations.tsv" --out "data/eval_sets/system/personal-pilot-$batch"
```

## 6. 结果登记

每次运行分配唯一 Run ID，原始逐条结果写入独立的 `outputs/` 子目录。可复用的文字报告放入 [docs/experiments](../../experiments/)，在下表追加记录。报告登记代码/工作树与模型身份、数据和评分器版本、唯一改变项、独立组数、修复及新增错误；列出**基线 → 候选、差值、95% 区间**和适用范围。资源、系统副作用和无法测得的项目一并填写，缺失项记 `null` 及原因。

| 阶段 / 日期 | 数据与比较 | 当前结果 | 证据位置 |
|---|---|---|---|
| ASR-001 历史对照 · 2026-12-05 | 技术合成，24 个文本组；S0 / Q0 / X0 | 原始模型描述性对照已完成，详见第 1 节 | `outputs/voice-benchmark-11-2026-12-05/asr-*.json` |
| ASR-000 局部验证 · 2026-12-06 | 430＋72 条清单校验；S0 的 `tech-001-Vivian` | 502 个不同音频哈希；当前 FP32 解码与存档文本一致 | `data/eval_sets/asr/qwen3-asr-public-v2/manifest.jsonl`、`data/eval_sets/asr/qwen3-asr-technical-v1/manifest.jsonl` |
| 数据就绪 · 2026-12-06 | ASCEND 五个公开分片；本人 100 条评测录音 | 分片哈希与本人清单已校验，尚未运行候选评测 | `data/raw/ascend/`、`data/eval_sets/asr/personal-regression/manifest.jsonl` |
| ASR-002/003/004 · 2026-12-07 | 540 条 ASCEND 训练录音，45 分钟。原版与第 3 轮 CPU FP32 ONNX 对照 | 本人混说 MER 9.62% → 9.53%（−0.09 个百分点，107 → 106 个错误），纯中文 CER 1.60% → 1.60%，离线解码 P95 162.8 → 167.8 ms。混说只有 7 个会话，按仓库规则不计算配对 95% 区间。保留原版作为默认。 | `outputs/ascend-sensevoice-pilot-v1/train-2026-12-07/` 下 `pilot-checkpoint-audit.json`、`ab/selection.json`、`ab/comparison.json` |
| 两小时训练集 · 2026-12-07 | 保留 540 条 ASCEND，加入 1,317 条 NTUML2021、409 条 YODAS 清洗版 | 2,266 条，共 7,208.58 秒。FunASR 输入已生成，沿用 137 条 ASCEND 验证集。新增转写尚未逐条试听，仍缺 `ONNX`、`TensorRT`、`KV Cache`。 | `data/splits/sensevoice-technical-2h-v1/snapshot.json`、`outputs/sensevoice-2h-2026-12-07/funasr-data-check.json` |
| 本机学习率对照 · 2026-12-07 | 两组共用一张 RTX 5070 Laptop GPU，峰值学习率 `1e-5` / `2e-5` | 用户叫停，两组最后记录均为第 185 步，最近持久化检查点均为第 106 步。整卡显存采样峰值 6,756 MiB，未运行候选评测。 | `outputs/sensevoice-local-lr-ab-2026-12-07/` 下两组训练日志、检查点和 `resources.csv` |
| 本机续跑与评测 · 2026-12-07 | 从第 106 步恢复，两组均完成 1,323 步。按 ASCEND 验证 MER 选点，CPU FP32 ONNX 在同一份本人录音上对照 S0 | 本人混说 MER 为 S0 9.62%、`1e-5` 9.62%、`2e-5` 9.44%。后者 3 条错误数减少、1 条增加，净少 2 个错误，有净收益的会话为 2 个。三组纯中文 CER 均为 1.60%。7 个混说会话未达到计算配对 95% 区间的最低组数。 | `outputs/sensevoice-local-lr-ab-2026-12-07/checkpoint-selection.json`、`comparison.json` |

### 首轮 Pilot 配置与曲线

- 冻结编码器，更新 CTC 输出层和查询嵌入，共 1,286 万可训练参数。AdamW 的 `betas=(0.9, 0.999)`、`eps=1e-8`、`weight_decay=0.01`，`WarmupLR` 预热 10 步后按步数平方根倒数衰减，峰值 `2e-5`。动态批次预算 2,000，FP32，梯度累积 1、范数裁剪 5、`seed=0`，关闭 SpecAugment。固定 3 轮，共 546 步，每轮验证，无早停。
- 每轮第 180/182 步的训练累计 loss 为 31.87 → 31.65 → 31.06，整轮 ASCEND 验证 loss 为 32.06 → 32.04 → 31.32。按 ASCEND 验证解码 MER 选择第 3 轮。本人录音只记录原版与入选权重的离线识别结果，未记录逐轮测试 loss。曲线见 `outputs/ascend-sensevoice-pilot-v1/train-2026-12-07/ab/sensevoice-loss-curves.png`。
- PyTorch 实际显存分配峰值 1.780 GiB，预留峰值 2.047 GiB。首轮未采集整卡和训练进程系统内存峰值。新一轮学习率对照的整卡采样单列，避免混用口径。

### 两小时本机对照结果

两组在第 546 步的 PyTorch ASCEND 验证 MER 均为 13.74%。`1e-5` 在该点入选，`2e-5` 在第 3 轮入选，MER 为 13.46%。两组导出 ONNX 后，ASCEND MER 分别为 13.66% 和 13.42%，与各自入选权重的 PyTorch 分数相差 0.08 和 0.04 个百分点。本人混说英文词命中为 S0 91/157、`1e-5` 91/157、`2e-5` 92/157。三组本人录音均无推理失败，整句解码 P95 分别为 167.3、169.1、165.6 ms。该轮尚无独立留出集、短停令或实时回放 A/B。

续跑墙钟用时 507.64 秒，包含恢复、训练、验证和写检查点。续跑期间整卡采样峰值为 6,155 MiB，两组进程树各自 RSS 峰值为 3,855.1 MiB 和 3,844.7 MiB。两组均正常退出。中断后的恢复保留了优化器和调度状态，检查点未保存完整随机数状态。

#### 本人混说错例

固定同一份本人评测清单，共 1,112 个混合计分单位。原版、45 分钟版和两小时 `2e-5` 版分别有 107、106 和 105 次编辑。相对于原版，两小时版有 7 条转写变化，其中 3 条少算一次编辑，1 条多算一次编辑。两小时版只更新了 CTC 输出权重与偏置及查询嵌入。

| 参考词 | 原版 | 两小时 `2e-5` | 编辑数变化 |
|---|---|---|---:|
| `benchmark` | `Bnchmark` | `benchmark` | −1 |
| `batch size` | `bach size` | `batch size` | −1 |
| `HiFi-GAN` | `highfi GEN` | `highfiGEN` | −1，术语仍错 |
| `KV Cache` | `KV catch` | `KVcach` | +1 |

`CER` 在原版和两小时版都被转写为 `CE2`，45 分钟版曾正确命中。两小时版混说英文词命中为 92/157，与 45 分钟版相同。按评测分词口径，两小时训练转写覆盖本人混说集 99 种英文词中的 28 种。两小时版漏掉的 65 次英文词里，50 次对应的词未出现在训练转写中。已覆盖的 `encoder` 和 `PyTorch` 则分别仍为 5/7、0/2。当前优先补术语覆盖和贴近实际读法的语音。有了新数据，再用相同训练数据对照冻结与解冻末层。

### 下一轮训练语料筛查

下一轮优先找中文为主、夹带英文技术词的已切分语音。每条须有对应逐句转写和可下载的音频。先查 `ONNX`、`KV Cache`、`tokenizer`，同时保留 `ASR` 和 `PyTorch` 的命中片段。允许从多个数据集各取少量样本，按源录音、音频哈希及规范化转写去重，沿用独立的评测清单。

| 数据源 | 2026-12-07 核验结果 |
|---|---|
| 本机 NTUML2021 与 YODAS 混说子集 | 扫描全部 57,768 条训练转写，前三个优先词无命中。只剩 1 条含 `PyTorch` 的未用片段（1.80 秒）和 1 条含 `ASR` 的未用片段（分写为 `a s r`，1.07 秒，低于现有 1.25 秒下限）。两条均仅核对音频头，尚未试听。 |
| CS-Dialogue | 已发布短 WAV 和人工转写。公开训练转写的 26,277 条记录中，未检出这五个术语的标准拼写。 [短音频与训练转写索引](https://huggingface.co/datasets/BAAI/CS-Dialogue/tree/main/data/index/short_wav/train) |
| DOTA-ME-CS | 扫描公开的长、短句转写，共 12,011 条文本记录，未检出这五个术语。 [转写文件](https://github.com/zifanwei/asr-code-switch/tree/main/data/recorded_text) |
| Emilia-YODAS 中文预切分版 | 25,559 条已切分音频及对应转写，使用 CC BY 4.0，登录并接受条款后自动开放。术语命中尚未核验。 [数据卡](https://huggingface.co/datasets/dabsdamoon/emilia-yodas-zh-ready) |

目前未确认有可直接补入训练集的新增 `ONNX`、`KV Cache` 或 `tokenizer` 片段。下一轮补数依据是已核验术语片段的条数与来源数。

### 后续可选的 Colab 对照

1. 优先使用用户已有的每月 200 个 Colab 计算单元。L4 可用时优先尝试，T4 也可作为候选。暂未上传或开始 Colab 训练。现有约 1.2 GB 的本地训练包使用双 GPU 启动入口。若 Colab 只分到一张卡，需提供同卡双进程入口并先短跑确认资源。两组可以同时运行，共用单卡时的墙钟收益待测。
2. 把训练包复制到 Colab 本地盘再解包和读取 WAV。本人录音留在本机。用同一份训练清单、原始权重、设备、精度、随机种子、批次和冻结范围，只改峰值学习率 `1e-5` / `2e-5`。先短跑 50–100 步核对吞吐与额度，再比较第 546 步和第 3 轮的 ASCEND 验证 MER。保留第 546 步和每轮末权重及日志，回存后断开并删除运行时。
3. 用本机录音对比原版与入选权重，记录混说 MER、术语命中、纯中文 CER 和推理失败。是否延长到第 5 轮看验证指标和通用回归。本人混说继续投入门槛仍为 MER 至少下降 2 个百分点，且收益出现在多个会话。单卡 Colab 的速度、实际算力消耗和新权重收益均待测。
