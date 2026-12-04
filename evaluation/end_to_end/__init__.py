"""VoiceAgent module package."""

REPLAY_PROTOCOL = "pi-local-software-realtime-v3"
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
