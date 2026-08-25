"""Consumer-declared input label names for TranscriptionAgent."""

INPUT_LABEL_SOURCE_MEDIA = "source_media"

# OPTIONAL story-grounded glossary source — the shot-rich story plan / screenplay
# the transcribed media was generated from. Its authored proper nouns / coined
# terms are the ground truth the ASR is trying to recover, so the LLM cleanup
# uses it to fix homophone slips. Absent for raw user-uploaded media (then the
# cleanup runs without a glossary, as before).
INPUT_LABEL_STORY = "story"

