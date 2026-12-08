# ASR 基准新增公开测试语料

第二版包含 430 段音频，共 26 分 04.52 秒。前 300 段及其清单记录与 Qwen3-TTS 第一版逐条一致。新增的 130 段来自以下测试集。

| 数据集 | 划分 | 片段数 | 时长 | 抽样来源 |
|---|---|---:|---:|---|
| AISHELL-1 | test | 50 | 233.96 秒 | [逐句音频镜像和原始转写表](https://huggingface.co/datasets/shenyunhang/AISHELL-1/tree/2724409d538167445e43ebf846990319f12a1cbf) |
| WenetSpeech | TEST_NET | 50 | 189.16 秒 | [测试集镜像](https://huggingface.co/datasets/zxsddcs/wenetspeech_S/tree/996d25b89a5220d4b19c6bfa87ae74c4fe504fea/TEST_NET) |
| LibriSpeech | test-clean | 30 | 177.72 秒 | [OpenSLR 的 Hugging Face 数据集](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test) |

每个数据集按 10 个固定位置取样。AISHELL-1 涉及 10 位说话人，WenetSpeech 涉及 36 个原始音视频，LibriSpeech 涉及 11 位说话人。清单保存数据集版本、原始片段 ID、划分、行号、原始参考转写及输出音频的 SHA-256。抽样音频统一保存为单声道 16 kHz PCM16。

公开数据通过 Hugging Face 逐条读取。AISHELL-1 转写表在内存中与音频 ID 配对，本地仅保存抽取后的测试片段。WenetSpeech 发布方将下载用途限定为非商业，并说明音视频权利仍归原权利人。LibriSpeech 使用 CC BY 4.0。 [AISHELL-1 发布页](https://www.openslr.org/33/) · [WenetSpeech 发布条款](https://wenet-e2e.github.io/WenetSpeech/#license) · [LibriSpeech 发布页](https://www.openslr.org/12/)

## 本机实测

四个 ASR 后端各跑完 430 段，失败数均为 0。表中的错误率来自新增公开语料，RTF 与整句 P95 来自全部 430 段。

| 后端 | AISHELL-1 CER | WenetSpeech CER | LibriSpeech WER | 总 RTF | 整句 P95 |
|---|---:|---:|---:|---:|---:|
| Whisper base | 22.79% | 26.88% | 8.04% | 0.040 | 328 ms |
| SenseVoice-Small | 6.61% | 7.60% | 5.80% | 0.032 | 218 ms |
| Whisper large-v3-turbo | 9.14% | 11.15% | 4.69% | 0.047 | 271 ms |
| Qwen3-ASR 0.6B | 2.81% | 4.79% | 4.46% | 0.143 | 927 ms |

更新评测入口后，用 Whisper base 在旧版 300 段上复测，逐句转写 300/300 一致。CER 保持 15.136%，英文 WER 保持 1.375%，差值均为 0 个百分点。整句 P95 从 169.37 ms 到 156.37 ms，RTF 从 0.03559 到 0.03228。精度持平，计时差来自两次测量，未改动识别算法。逐条报告保存在 `outputs/qwen3-asr-public-results/`。

## 复测

从仓库根目录运行。第一条命令需要已有的 `data/eval_sets/asr/qwen3-asr-v1/manifest.jsonl` 和对应 WAV。首次构建访问 Hugging Face，构建完成后重复运行只校验现有音频。

```powershell
.\.venv\Scripts\python.exe -m evaluation.asr.build_public_corpus
.\.venv\Scripts\python.exe -m evaluation.asr.qwen3_benchmark --corpus data/eval_sets/asr/qwen3-asr-public-v2 --engine whisper_base --out outputs/qwen3-asr-public-results/whisper_base.json
```

第二版清单的 SHA-256 为 `d53d940e1a51d3b2d52fcd48089fd680ef52f86e7249bea2aec9b45feaaa1f22`。候选版本用同一清单复测，可通过 `--baseline` 与第二版基线比较。比较入口会检查清单哈希。个人麦克风录音处于待补状态。
