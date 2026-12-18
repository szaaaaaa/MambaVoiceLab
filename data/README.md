# 数据存放规范

仓库内落盘的项目数据一律分类存入 `data/`（本机 `D:\voice-agent\data`）。这包括自采录音、下载或生成的语料、标注、处理后样本、特征、划分清单和 Benchmark 音频。训练和评测命令显式传入对应的数据目录。[PRD 数据存储规则](../docs/live/VoiceAgent_PRD.md#41-数据存储与防泄漏硬约束) · [Benchmark v2.1](../docs/live/VoiceAgent_Benchmark_v2.md)

## 目录分类

| 目录 | 内容 |
| --- | --- |
| `data/raw/<来源>/` | 下载的原始公开语料、压缩包与分片，保留来源和版本 |
| `data/recordings/<录制项目>/` | 自采原始音频、任务表、人工标注与校对导出，项目内按用途和会话区分 |
| `data/processed/<数据集>/` | 重采样、切分、对齐和增强后的训练样本、特征和模型所需标签 |
| `data/splits/<数据集>/` | 按完整会话或说话人划分的 `train`、`val`、`test` 清单 |
| `data/eval_sets/<模块>/<数据集>/` | ASR、TTS、系统回放和设备回环等评测输入，包括音频、任务、标注和清单 |

录音工具默认写入 `data/recordings/personal-asr/`，可用 `--root data/recordings/<录制项目>` 指定其他项目。确认用于 Benchmark 的导出后，将音频和清单作为一个目录登记到 `data/eval_sets/` 下对应模块。冻结的验收集保持只读，与训练、调参和回归数据隔离。迁移已有数据时保持清单内的相对路径，校验音频哈希，再更新使用该清单的命令或引用。

独立的实验报告、指标和日志放入 `outputs/`，模型权重放入 `models/`。当前有些 Benchmark 命令会把音频和报告写入同一目录，此时整次运行放在 `data/eval_sets/<模块>/runs/<运行名>/`，报告可单独归档到 `outputs/`。实际数据内容由 `.gitignore` 排除。公开语料仍可流式读取，生成的本地样本、特征和清单按上表存放。云端训练或备份沿用 `data/` 下的相对目录结构。

## E14 表征对齐语料

[来源、许可、复现命令和检查结果](../docs/live/research/E14_CORPUS.md)按版本维护。两套数据独立使用。

- `data/splits/alignment-text-v1/` 提供 `train.jsonl`、`dev.jsonl`、`holdout.jsonl`。用 `training.alignment_corpus.corpus("train", "moss")` 读问答或选 `"aishell3"` 读朗读正文。原始标注在 `data/raw/alignment-v1/`，不含 AISHELL-3 音频。
- `data/splits/ascend-alignment-v1/train.jsonl` 只用于训练。按 `wav` 字段从仓库根目录读取原有和新增录音。不要清理被引用的旧目录。
