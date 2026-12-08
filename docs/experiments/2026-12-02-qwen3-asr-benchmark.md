# Qwen3-TTS 合成语音上的离线 ASR 基准

## 本机实测

300 段音频共 963.68 秒。四个后端使用同一份清单，每个后端单独启动进程，均完成 300 次推理。硬件为 RTX 5070 Laptop，SenseVoice 使用 CPU ONNX。冻结清单的 SHA-256 为 `548d2adcfa4df276151024d8ebb605a78b08cdf179962adec6af9cafe5e97c1e`。

| 引擎 | 中文及混合 CER ↓ | 英文 WER ↓ | 术语命中 ↑ | 短指令正确 ↑ | RTF ↓ | 整句 P50 / P95（ms）↓ | PyTorch 峰值（MiB） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper base | 15.14% | 1.38% | 15/63 | 38/48 | 0.036 | 115 / 169 | 174 |
| Whisper large-v3-turbo | 15.09% | 0.34% | 48/63 | 45/48 | 0.050 | 157 / 197 | 1,598 |
| SenseVoice-Small | 6.21% | 2.75% | 34/63 | 44/48 | 0.069 | 211 / 354 | 0 |
| Qwen3-ASR 0.6B | 4.99% | 0.69% | 49/63 | 44/48 | 0.172 | 488 / 1,017 | 1,789 |

相对 Whisper base，Qwen3-ASR 的中文及混合 CER 降低 10.15 个百分点，术语多识别 34 次，整句 P95 增加 848 ms。Whisper turbo 的术语多识别 33 次，短指令多识别 7 条，整句 P95 增加 28 ms。此次改变的是评测工具。表中差异来自同一批输入上的后端选择。

两个待听审样本保留在总分中。`005-Ryan.wav` 对应“窗外有点吵，我把门关上”，时长 12.72 秒，Whisper base 只输出句号。`057-Ryan.wav` 对应“嗯”，时长 12.40 秒，三个后端都输出了额外词语。此类样本的误差可能来自合成发音，未经听审不能单独归因于 ASR。

旧版 8 条回放在抽取共享计时函数前后各跑一次，Whisper base 的 CER 为 28.43% → 28.43%，SenseVoice 为 13.73% → 13.73%，术语与指令命中数均持平。两轮机器计时波动较大，未据此认定运行时提速。完整逐句结果在 `outputs/qwen3-asr-results/`。

同版本重复运行 Whisper base，两轮的 300 条逐句转写完全一致，整句 P95 为 169.37 → 160.15 ms，RTF 为 0.03559 → 0.03334。两次运行相差约 9 ms，单次几毫秒的变化应结合更多重复测量判断。

## 复测

在仓库根目录运行下列 PowerShell 命令。生成器使用本地 Qwen3-TTS-12Hz-0.6B-CustomVoice 权重，首次运行合成音频，再次运行校验已冻结的音频。中断后执行同一命令会从已完成的批次继续。

```powershell
.\.venv\Scripts\python.exe -m evaluation.asr.build_qwen3_corpus
.\.venv\Scripts\python.exe -m evaluation.asr.qwen3_benchmark --engine whisper_base --out outputs/qwen3-asr-results/baseline.json
```

改动 ASR 后，保留原始 WAV、清单、评分脚本和基线报告，用相同引擎重新测量。候选报告保存基线指标、候选减基线的差值，以及所有转写或错误状态发生变化的样本。跨模型比较时可以切换 `--engine`。支持 `whisper_base`、`whisper_turbo`、`qwen3_asr`、`sensevoice`。

```powershell
.\.venv\Scripts\python.exe -m evaluation.asr.qwen3_benchmark --engine whisper_base --baseline outputs/qwen3-asr-results/baseline.json --out outputs/qwen3-asr-results/candidate.json
```

## 数据和指标

- `evaluation/asr/qwen3_prompts.tsv` 包含 100 条文本。20 条中文口语、20 条中英技术词、16 条短指令、12 条附和、16 条英文、16 条带停顿措辞的中文。每条由 Vivian、Ryan 和 Uncle_Fu 各读一次，共 300 段。三个音色共享文本，按内容计算样本量时应按 100 条计。
- `data/eval_sets/asr/qwen3-asr-v1/manifest.jsonl` 记录样本 ID、目标文本、类别、音色、语言、合成模型版本、批次种子、采样点数和 WAV 的 SHA-256。文件为单声道 16 kHz PCM16。跨机器评测应复制整套冻结的音频和清单。
- 中文及中英混合的 252 段合算字符错误率，纯英文的 48 段按词算 WER。术语召回按技术词组中参考文本的英文词计数，忽略大小写，按完整英文词匹配。短指令用归一化后的整句匹配。不同模型对数字、英文缩写的书写习惯会影响得分。
- 每个后端先预热一条。每段输入整句 PCM，经项目实际的 `process_chunk` 和 `finalize_utterance` 得到最终转写。RTF 是成功样本总识别时间除以其总音频时长。P50、P95 统计整句识别耗时，不包含文件读取、模型加载或播放。PyTorch 峰值只统计其 CUDA 分配器。
- 转写抛出推理错误时，报告保留样本与错误原因，质量指标按空转写计，命令在报告写完后返回非零。成功返回空文本也计入质量指标。报告同时给出失败数和空转写数。
- 附和、短指令、停顿句的标签仅描述文本内容。验证打断、误取消、端点、端到端延迟需要带播放状态和时间标注的实时回放。目标文本来自合成脚本，音频中合成器读错或漏读的词也会影响回环结果。
