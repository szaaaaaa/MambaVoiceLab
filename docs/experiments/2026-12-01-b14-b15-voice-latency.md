# B14/B15：实时打断、判停与首音延迟（2026-12-01）

基线：`development@0e017d5`。改动涉及 **ASR、Turn-taking / Pause Handling、Barge-in / Backchannel、TTS、端到端、资源**。流式打断只看 VAD 时长与转写，保留耳机/外放分流；没有使用未校准的 `p_floor_taking`，没有接入推测生成。

## 实测

| 模块 / 指标 | 改前 | 改后 | 差值 / 结论 |
| :--- | ---: | ---: | :--- |
| ASR / `asr.partial` 事件（7 条） | 695 | 32 | −663，有提升 |
| ASR / 实际解码次数（含 final） | 52 | 32 | −20，有提升 |
| ASR / 平均实际解码 RTF | 0.94079 | 0.45686 | −0.48393，有提升 |
| ASR / 混合字符 CER、技术词召回、短指令准确率 | 31.82%、33.33%、50% | 31.82%、33.33%、50% | 逐条转写不变，持平 |
| Turn-taking / EOT F1、Recall | 92.31%、85.71% | 92.31%、85.71% | 持平 |
| Turn-taking / VAD 最后人声到 EOT，实模型回放平均 | 1,100 ms | 420 ms | −680 ms，有提升 |
| Turn-taking / 已确认打断且纯停令，固定转写 WS 回放 | 1,100 ms | 220 ms | −880 ms，有提升 |
| Pause Handling / 犹豫尾词和未闭合逗号，固定转写 WS 回放 | 1,100 ms | 1,100 ms | 持平 |
| Pause Handling / 200 ms 句中停顿误截断（1 个标注样例） | 0/1 | 0/1 | 持平 |
| Barge-in / 控制器取消召回 | 4/4 | 4/4 | 持平 |
| Barge-in / 虚拟起音到发出取消命令 P50 / P95 | 1,500 / 1,500 ms | 420 / 1,353 ms | −1,080 / −147 ms，有提升 |
| Barge-in / 误打断（含外放回声） | 1/3 | 0/3 | −33.33 pp，有提升 |
| B14 / 纯停令误提交 LLM | 2/2 | 0/2 | −100 pp，有提升 |
| Backchannel / 附和误取消 | 0/2 | 0/2 | 持平 |
| TTS / 首个短句在首个文本 delta 派发（固定「我来看看报错。」） | 否，等后文或 flush | 是 | 有提升 |
| TTS / 平均首包 TTFA | 12,206.00 ms | 494.03 ms | −11,711.97 ms，有提升 |
| TTS / 平均合成 RTF | 6.36919 | 0.40228 | −5.96691，有提升 |
| TTS / 固定回复回环 CER | 0% | 22.22% | +22.22 pp，退化 |
| 端到端 / 测试音频尾音→首个可听样本 P50 / P95 | 13,522.56 / 15,823.18 ms | 1,093.37 / 1,123.63 ms | −12,429.19 / −14,699.55 ms，有提升 |
| 资源 / 同卡 PyTorch 峰值显存 | 2,277.91 MiB | 2,248.32 MiB | −29.59 MiB，本次略降 |

- ASR 与 EOT：RTX 5070 Laptop、Whisper base 本地缓存、Silero ONNX。前后重放同一套 7 条缓存合成语音。短附和的 VAD 漏检未改善。固定转写 WS 用例另验证完整句 420 ms、纯停令已实际发出取消时 220 ms、没有打断时纯停令仍按普通句处理。WS PCM 非本地设备、固定判停及 PTT 的既有判停契约未改变。
- Barge-in：`evaluation/interruption/metrics.py` 读取 Pi 控制器的固定事件时序。快速停播事件在 320/320/520 ms 发取消；无 partial 的兜底用例仍在模拟的 1,500 ms 出 final 时取消。不是声卡物理停止延迟；不能据此承诺每次真实人声都在 500 ms 内停播。
- TTS / 端到端：每种设置预热一次，测 3 次固定短回复；旧会话显式选择 Qwen3，新会话尊重同一后端的 Melo 默认选择。均在本地 WS 下用真实模型，尾音以输入 PCM 末尾为准，首音基于软件播放队列振幅阈值；不含 LLM、声卡和外部服务。Melo 回环把「报错」转写成了「帽子」或「报处」；这条样例的回环指标确有退化，不能代替听感/MOS 评估。可用 `/voice engine qwen3` 手动切回。

额外验证：`evaluation.end_to_end.run_real_4model_benchmark` 前后各跑一次，均实际加载四模型和 Qwen3 PyTorch，输出在 `outputs/b14-b15/real-*.json`；两次生成的音频长度不同（5.84/6.40 s），只作加载/推理回归检查，不用于归因首包收益。可选 TensorRT 冒烟：本机 manifest 和三个引擎可加载（30.58 s），一条回复的首块 1,482.37 ms、23,040 个采样 @ 24 kHz。未接入主链路：当前本地 runner 在事件循环同步取下一块、每块标记为整句字符跨度，尚未通过主链路停播和播放游标验收。

## 复测入口

- `python -m evaluation.asr.replay_realtime --out outputs/b14-b15/asr-after.json`：使用相同缓存 PCM；同时调用 ASR 与 Turn-taking / Pause Handling 指标。
- `VOICE_AGENT_REPLAY_REPORT=1 npm test -- tests/ts/pi-voice.test.ts`：输出 `BARGE_REPLAY` 和 `PROFILE_REPLAY`；基线的新增断言预期失败。Python `tests/test_realtime_asr_input.py -k local_ws_adaptive` 以同一环境变量输出 `EOT_REPLAY`。
- `python -m evaluation.end_to_end.run_voice_reply_replay --out outputs/b14-b15/reply-after.json`：输出 TTFA、TTS RTF、回环 CER、近似端到端延迟和峰值显存；基线代码运行同一脚本，并传 `--engine qwen3` 重现旧控制器的显式覆写。
- 用基线工作树导入 `inference`；`HF_HOME` 与 `data/eval_sets/asr/asr-realtime-corpus` 指向相同的本地目录。原始结果保存在 `outputs/b14-b15/`。
