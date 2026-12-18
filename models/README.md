# Local Models & Checkpoints Directory

此目录用于存放本地推理所需的预训练模型缓存与离线微调产出的 Checkpoint 注册表。
为避免大体积权重文件进入 Git 仓库，除说明文件外的所有权重文件（`*.pt`、`*.safetensors`、`*.nemo`、`*.onnx` 等）均已被 `.gitignore` 忽略。

## 推荐子目录约定

- `models/hf_cache/`：Hugging Face 模型缓存（`HF_HOME`）
- `models/asr/`：Nemotron Streaming 基础权重与微调 Checkpoint
- `models/tts/`：Qwen3-TTS 0.6B 基础权重、音色参考音频特征与微调权重
- `models/turn_adapter/`：Causal GRU Turn Adapter 训练权重、阈值校准元数据和 [Smart Turn v3.2 CPU ONNX](https://huggingface.co/pipecat-ai/smart-turn-v3/blob/main/smart-turn-v3.2-cpu.onnx)。将 Smart Turn 权重保存为 `models/turn_adapter/smart-turn-v3.2-cpu.onnx`，SHA-256 为 `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`。
- `models/registry.json`：本地模型版本注册清单（记录 Checkpoint 哈希、训练实验 ID 与精度配置）

## Pi 语音设置的本地模型

**[全 Qwen 本地双工（实验）](../docs/live/engineering/PI_ALL_QWEN_DUPLEX.md)** 使用以下本机文件，切换选项不会下载模型。

- 识别使用 `models/asr/speech-cpp/Qwen3-ASR-0.6B-Q4_K.gguf` 和 `models/haru/speech-0.12.0/speech.exe` 所在目录的 Vulkan 运行库。该目录只复用 speech.cpp，无需加载 Haru 权重。本机量化文件 SHA-256 为 `e747617768900569e774864a4dbf22a1c1f59820120e493fe8822f5da295aa49`。
- 对话使用 `models/local-voice/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` 和 `models/local-voice/cuda13/llama-server.exe`。
- Pi 本地双工的两套 MoE 实验选项沿用上面的识别和下面的合成。两者使用 `models/local-voice/llama-b13171/llama-server.exe`，仅对该子进程将 `models/local-voice/cuda13/` 加入动态库搜索路径。模型文件及固定版本见[实测记录](../docs/live/engineering/PI_ALL_QWEN_DUPLEX.md#8-本地-moe-对照--2026-12-14)。
  - Ling 使用 `models/local-voice/Ling-3.0-tiny-GGUF/Ling-3.0-tiny-Q4_K_M.gguf`。
  - Qwen4 使用 `models/local-voice/Qwen4-35B-A3B-GGUF/UD-IQ2_XXS/` 下的 `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` 和 `Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`，两个分片都必须存在。
  - [Windows 桌面助手](../docs/live/research/CU10_WINDOWS.md)和 [CU09 隔离回归](../docs/live/research/CU09_MVP.md)另需 [mmproj-F16.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-F16.gguf)，放在 `models/local-voice/Qwen4-35B-A3B-GGUF/`。大小 899283200 字节，SHA-256 为 `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6`。缺少视觉模块时启动失败，不自动下载或切换纯文本。
- 合成使用 `models/tts/qwen3_trt/trt_manifest.json` 指向的 Qwen3-TTS 12Hz 0.6B CustomVoice 权重及同目录 `engines/` 下的 Talker、Code Predictor 和声码器。引擎与本机环境相关，见[导出脚本](../scripts/export_qwen3_tts_trt.py)。

- **X-ASR INT8**：把 [Sherpa-ONNX 160 ms 中英标点版](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html)解压到 `models/asr/`，保留发布包的目录名。实时调度使用现有 Silero VAD，X-ASR 负责流式转写。
- **CosyVoice 3 0.5B**：把 [官方权重](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)的 `cosyvoice3.yaml`、`llm.pt`、`flow.pt`、`hift.pt`、`campplus.onnx`、`speech_tokenizer_v3.onnx` 和 `CosyVoice-BlankEN/` 下载到 `models/tts/Fun-CosyVoice3-0.5B-2512/`。将 [QwenAudio/CosyVoice](https://github.com/QwenAudio/CosyVoice) 检出到 `models/tts/CosyVoice-runtime/` 并初始化 `third_party/Matcha-TTS` 子模块。本机验证使用源码版本 `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`。
- **Windows 运行时**：保持项目现有 CUDA PyTorch。在项目虚拟环境中安装 `conformer==0.3.2 diffusers==0.32.2 hyperpyyaml==1.2.3 inflect==7.3.1 lightning modelscope==1.20.0 openai-whisper==20250625 x-transformers==2.11.24 pyworld==0.3.5 gdown rich hydra-core matplotlib wget==3.2 torchcodec==0.11.1`。TorchCodec 0.11.1 配合 PyTorch 2.11。将 [FFmpeg 8.1 Windows 共享构建](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/latest)解压到 `models/tts/CosyVoice-ffmpeg/`，保留包含 `bin/avcodec-62.dll` 的发布目录。文本切分使用上游内置前端。
- **WebRTC APM**：安装 `pywebrtc-audio==0.2.0`。外放模式启用 AEC3、NS 和 AGC2，耳机模式保留 NS 和 AGC2。NS 使用 12 dB 档位，AGC2 的自适应增益上限为 6 dB。
