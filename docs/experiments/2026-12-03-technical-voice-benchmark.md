# VoiceAgent 中文技术语音回归

这套评测用于判断一次组件改动是否改善 VoiceAgent 的常用场景。输入以中文为主，包含英文技术词、短操作指令和对话中的停顿与附和。现阶段已增加离线技术词基准，其余组件沿用仓库的评测入口。

## 每次改动如何评

1. 先声明组件、预期收益和可接受的退化幅度。ASR 术语改动看术语命中和混合句 CER，同时查看整句 P95、RTF 和失败数。模型和语言配置也要记入报告。
2. 基线与候选使用同一清单、音频和评分规则，同机运行并预热。评估代码改动时固定模型和运行配置，评估模型切换时只替换模型。计时至少重复同一版本以了解机器波动。
3. 查看总体差值和受影响样本。技术词按标注的完整英文词匹配，忽略大小写。配对区间按文本抽样，将同一句的三个音色作为一组。区间跨零时，当前样本对收益方向的证据不足。确定性失败按具体用例报告。

| 改动组件 | 主要验收指标 | 相关检查 |
|---|---|---|
| ASR | 中文技术句 CER、术语命中、短指令正确率 | 通用中文和英文、RTF、P95、失败数 |
| Turn-taking / Pause Handling | EOT Recall、判停延迟、句中误截断率 | 标注尾音与停顿的中文技术句，需要通过实时输入回放 |
| Barge-in / Backchannel | 停播延迟、打断召回、附和误取消率 | 配上正在播报的状态，检查旧任务取消与错误停播 |
| TTS | 首包 TTFA、RTF、中文技术词可懂度 | 固定回复做回环，关键词发音结合听审 |
| 端到端 | 用户尾音到首个可听音频 P50 / P95 | 固定回复测模块延迟，另按真实交互测设备与并发影响 |

## 离线 ASR

技术词集使用 24 条中文技术句和 3 个 Qwen3-TTS 音色，共 72 段。每条有一个明确的目标词。核心词 `encoder`、`transformer`、`database` 分别有 5、5、6 条不同上下文。合成输入适合稳定回归。遇到多个模型都读偏的样本，需要听审后才能归因。

430 段旧版语料同时提供通用识别检查，其中包含公开中文、公开英文、合成指令和已有混合用例。纯英文 WER 作为覆盖项。用户的麦克风录音可用来检验目标设备和真实说话习惯。

```powershell
.\.venv\Scripts\python.exe -m evaluation.asr.build_qwen3_corpus --technical
.\.venv\Scripts\python.exe -m evaluation.asr.qwen3_benchmark --corpus data/eval_sets/asr/qwen3-asr-technical-v1 --engine whisper_base --out outputs/qwen3-asr-technical-results/baseline.json
.\.venv\Scripts\python.exe -m evaluation.asr.qwen3_benchmark --corpus data/eval_sets/asr/qwen3-asr-technical-v1 --engine whisper_base --baseline outputs/qwen3-asr-technical-results/baseline.json --out outputs/qwen3-asr-technical-results/candidate.json
```

首次运行构建音频，后续运行验证冻结清单和文件哈希。候选报告中的 `comparison.keywords` 包含逐词前后命中、涨跌样本 ID 和召回差值的 95% 重采样区间。

## 本机基线

技术词集共 300.24 秒。两个后端均成功完成 72 段。此轮用模型切换验证前后比较功能。

| 指标 | Whisper base | Qwen3-ASR 0.6B | 差值 |
|---|---:|---:|---:|
| 混合句 CER | 22.47% | 5.07% | −17.40 个百分点 |
| 目标词命中 | 25/72 | 58/72 | +33 |
| encoder | 0/15 | 15/15 | +15 |
| transformer | 12/15 | 15/15 | +3 |
| database | 9/18 | 14/18 | +5 |
| 整句 P95 | 188.66 ms | 607.34 ms | +418.67 ms |
| RTF | 0.0320 | 0.1241 | +0.0921 |
| PyTorch 峰值显存 | 174.37 MiB | 1,789.16 MiB | +1,614.80 MiB |

Qwen3-ASR 新增 36 个命中，丢失 3 个命中。目标词召回提升 45.83 个百分点，按同句文本分组重采样的 95% 区间为 +29.17 至 +62.50 个百分点。该区间基于当前的 24 条文本和三个合成音色。

Whisper base 同版本复跑时，逐句转写 72/72 一致，目标词命中与 CER 持平，P95 从 188.66 到 187.51 ms。更新评测入口后复跑原有 430 段，逐句转写 430/430 一致，中文及混合 CER 19.358%、纯英文 WER 5.413%，前后差值均为零。原有集两轮 P95 为 327.57 和 248.95 ms，本次没有对这种计时波动做因果归因。

冻结清单的 SHA-256 为 `3243946b620acc4d807a5193600ea5042c5368c56c35bf0850c44d63b6a96266`。逐句结果保存在 `outputs/qwen3-asr-technical-results/`。
