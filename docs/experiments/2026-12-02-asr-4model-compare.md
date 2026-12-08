# ASR 四模型同语料对比评测（2026-12-02）

受影响模块：**ASR**（`evaluation/asr/metrics.py`、`evaluation/asr/compare_asr_models.py`）与 **资源**（VRAM / RTF / 单句耗时）。其余模块（Silero VAD、CausalTurnGRU、MeloTTS / Qwen3-TTS、AEC）保持不变。

测试环境：NVIDIA GeForce RTX 5070 Laptop GPU（8 GB），语料为 `data/eval_sets/asr/asr-model-ab-corpus`（8 条 16 kHz 中文同音词 / 中英混合技术词 / 短指令音频，与既有 `outputs/asr-model-ab.json` 保持同一测试集）。所有模型均从 `D:\voice-agent\models` 本地离线加载，切换模型前显式释放显存。

## 核心指标对比（改前基线 vs 新增三模型）

| ASR 模型 | 运行设备 | CER ↓ | WER ↓ | 技术词召回 ↑ | 短指令准确率 ↑ | 平均 RTF ↓ | 平均耗时 (ms) | P95 耗时 (ms) | 加载耗时 (s) | 峰值 VRAM (MB) | 相对基线结论 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Whisper base（基线）** | CUDA BF16 | 28.43% | 87.50% | 20.0% (1/5) | 0.0% (0/2) | 0.1011 | 155.2 | 216.8 | 14.71 | 174.4 | 基线 |
| **Whisper large-v3-turbo** | CUDA BF16 | 20.59% | 87.50% | 40.0% (2/5) | 0.0% (0/2) | 0.1420 | 195.3 | 246.8 | 1.96 | 1,599.0 | 精度有提升（CER −7.84 pp），延迟略增、显存 +1,424.6 MB |
| **Qwen3-ASR 0.6B** | CUDA BF16 | **10.78%** | **50.00%** | 40.0% (2/5) | **100.0% (2/2)** | 0.5485 | 717.7 | 897.2 | 6.16 | 1,799.6 | 精度大幅提升（CER −17.65 pp、指令 +100 pp）；耗时与显存退化（+562.5 ms、+1,625.2 MB） |
| **SenseVoice-Small (ONNX)** | CPU ONNX | 13.73% | 62.50% | 40.0% (2/5) | 50.0% (1/2) | **0.0533** | **73.1** | **98.3** | 2.53 | **9.1** | 精度与速度双提升（CER −14.70 pp、RTF −0.0478、零显存） |

> 切换释放验证：热切换卸载后 CUDA 已分配显存回落至 **9.1 MB**（仅保留 PyTorch CUDA 上下文），无显存泄漏。

## 逐句转写对比

| 参考文本 | Whisper base（基线） | Whisper large-v3-turbo | Qwen3-ASR 0.6B | SenseVoice-Small (ONNX) |
| :--- | :--- | :--- | :--- | :--- |
| 请用繁体字写这段话 | 用反替字写这段话。 | 你用繁体字写这段话, | 你用繁体字写这段话。 | 你用繁体字写这段话。 |
| 我们需要核对翻译的原文 | 我们需要和对翻译的原文。 | 我们需要和对翻译的原文 | **我们需要核对翻译的原文。** | **我们需要核对翻译的原文。** |
| 这份方案的实施范围有限 | 这份方案的实施范围有限。 | 这份方案的实施范围有限, | **这份方案的实施范围有限。** | **这份方案的实施范围有限。** |
| 给我重点讲讲encoder的模块 | 由我重点将讲NCLDR的模块 | 给我重点将蒋燕CUDR的模块。 | 给我重点讲讲N C U D E R的模块。 | 给我重点讲讲验CODR的模块。 |
| 解释一下transformer和encoder的区别 | 即使一下Transformer和NCLD2的区别。 | 即是以下Transformer和NCUDR的区别。 | 解释一下Transformer和NCDR的区别。 | 解释一下transformer和DNCOUD2的区别。 |
| 先训练transformer再评估encoder | 连讯年传sformer在评估E&CUDR | 先训练Transformer再评估1NCUD啊。 | 训练 Transformer，在评估 ENSUDR。 | 连训练transformer在评估ENCUDR。 |
| 停下 | 以下 | 以下 | **停下。** | **停下。** |
| 继续说 | 一许说 | 一许说, | **继续说。** | 一许说。 |

> 注：合成语料中 MeloTTS 对英文词 `encoder` 的发音本身偏离（读作类似 "en-cu-der"），因此四款模型均未将其拼写为 `encoder`；对发音清晰的 `transformer`，新增三款模型召回率均为 2/2（100%），基线仅 1/2。建议在 PiAgent 桌面端中直接用真实人声进行二次主观对比。

## 复测命令

```powershell
.\.venv\Scripts\python.exe -m evaluation.asr.compare_asr_models --corpus data/eval_sets/asr/asr-model-ab-corpus --out outputs/asr-4model-compare.json
```
