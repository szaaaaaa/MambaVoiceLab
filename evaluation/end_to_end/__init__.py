"""VoiceAgent module package."""

REPLAY_PROTOCOL = "pi-local-software-realtime-v3"
REPLAY_ASR_ENGINES = ("whisper_base", "whisper_turbo", "qwen3_asr", "sensevoice", "x_asr", "qwen3_gguf")
REPLAY_TTS_ENGINES = ("melo", "qwen3", "cosyvoice3", "qwen3_trt")
ACCEPTANCE_CLUSTER_BY = {"cross-speaker": "speaker_id", "personal-session": "session_id"}
CLUSTER_BY = ("auto", "speaker_id", "session_id", "text_group_id")

TIMING_METRICS = (
    "vad_onset_ms",
    "vad_input_onset_error_ms",
    "vad_input_tail_error_ms",
    "estimated_front_loss_ms",
    "estimated_tail_loss_ms",
    "first_partial_ms",
    "ttfs_ms",
    "commit_ms",
    "software_first_audio_ms",
    "software_valid_first_audio_ms",
    "software_content_first_audio_ms",
    "software_valid_content_first_audio_ms",
    "cancel_sent_ms",
    "software_stop_ms",
    "software_resume_ms",
)


def add_pipeline_arguments(parser):
    parser.add_argument("--audio-frontend", choices=("legacy", "webrtc"), default="legacy")
    parser.add_argument("--turn-strategy", choices=("fixed_silence", "vad_only", "smart_turn", "adapter", "hybrid"))
    parser.add_argument("--barge-in", choices=("partial", "final"))
    parser.add_argument("--playback-profile", choices=("headphones", "speakers"))
