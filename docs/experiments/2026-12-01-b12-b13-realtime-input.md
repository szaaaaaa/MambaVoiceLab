# B12/B13：实时输入与耳机模式回归评测（2026-12-01）

受影响模块：**ASR、Turn-taking、Pause Handling、Barge-in、Backchannel**，以及本机麦克风采集/重采样。基线为 `development@ae7efbd`；两次回放使用同一组缓存 PCM、RTX 5070 Laptop、Whisper base（`zh`）、Silero ONNX 和现有 Hybrid Turn Adapter。语料为本地 Melo 合成，场景包含 20 秒空闲后接 2 秒语音、中英混说、同音词、200 ms 句中停顿以及播报期间弱音。不是现场人声/真实声学回声测量。

| 模块 / 指标 | 改前 | 改后 | 差值 / 结论 |
| :--- | ---: | ---: | :--- |
| ASR / 空闲 20 s 场景首次 decode 输入 | 20,180 ms | 620 ms | −19,560 ms，有提升 |
| ASR / 同场景 final decode 输入（含尾部判停静音） | 23,100 ms | 3,300 ms | −19,800 ms，有提升 |
| ASR / 同场景 decode 次数（含 final） | 38 | 10 | −28，有提升 |
| ASR / 混合字符 CER | 33.33% | 31.82% | −1.51 pp，有提升 |
| ASR / 技术词召回（1/3） | 33.33% | 33.33% | 0 pp，持平 |
| ASR / 弱音短指令准确率（1/2） | 50% | 50% | 0 pp，持平 |
| ASR / 平均 decode RTF（含 partial 和 final） | 3.68721 | 0.93135 | −2.75586，有提升 |
| Turn-taking / EOT F1 / Recall | 92.31% / 85.71% | 92.31% / 85.71% | 持平 |
| Turn-taking / 末次 VAD 人声到判停 | 1,100 ms | 1,100 ms | 持平 |
| Pause Handling / 句中停顿误截断（1 个标注停顿） | 0% | 0% | 持平 |
| Barge-in / 控制器取消召回（2 个真插话） | 50% | 100% | +50 pp，有提升 |
| Barge-in / 控制器误打断率（3 个负例） | 0% | 0% | 持平 |
| Barge-in / `asr.final` 到发出取消命令 P95 | 0.05 ms | 0.08 ms | +0.03 ms；样本从 1 增至 2，仅为进程内处理时间 |
| Backchannel / 控制器附和误取消率（2 个附和） | 0% | 0% | 持平 |
| Backchannel / 55.75 ms 弱附和触发 VAD | 否 | 否 | 持平，仍未检测到 |
| 采集 / 耳机模式播报期弱麦克风增益 | 0.08× | 1.00× | +21.94 dB，有提升 |
| 采集 / 48→16 kHz，10 kHz 折到 6 kHz 的幅度 | −4.02 dBFS | −79.35 dBFS | −75.33 dB，有提升 |

控制器回放发送已标注的 `asr.final`，覆盖用户在耳机模式下复述助手说过的话、外放回声、真插话和附和；使用 `evaluation/interruption/metrics.py` 计算。未测真实硬件尾音到静音的停止延迟、真实房间 ERLE 或自然人声准确率。合成同音词样例的错误从「反体」变成了「房屏」，播报中「停下」也仍被识别错误。这个改动修复输入丢失和空闲污染，不宣称解决模型同音消歧或英文术语误识别。

## 复测

- 两个版本用同一份脚本 `python -m evaluation.asr.replay_realtime --corpus <共享目录> --out <结果.json>`；在基线可从外部执行现版本脚本，优先用基线工作树导入 `inference`，并设置 `HF_HOME` 指向共享本地缓存。
- `VOICE_AGENT_REPLAY_REPORT=1 npm test -- tests/ts/pi-voice.test.ts` 输出控制器回放；基线会在耳机断言处预期失败。把回放 JSON 的 `label`、`cancelled`、`dispatchMs` 交给 `evaluate_interruption`。
- 耳机开启：`/voice playback headphones`；恢复外放保护：`/voice playback speakers`（默认）。不要在外放时使用耳机模式。
- pytest：16 → 22 通过；npm test：22 → 23 通过；`npm run typecheck` 与 `python -m mypy inference evaluation` 通过；Ruff 检查所有受版本控制和本次新增的 Python 文件通过。全目录 Ruff 的 4 个现存错误均来自未跟踪的 TRT 文件，未修改。
