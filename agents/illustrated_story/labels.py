"""Consumer-declared input label names for IllustratedStoryAgent."""

INPUT_LABEL_CREATIVE_BRIEF = "creative_brief"
# Optional: a transcription of a user-SUPPLIED audio recording whose spoken
# words ARE the content (a recited poem, a podcast, a read-aloud story). When
# present, the narration script IS those words verbatim — not an invented text.
INPUT_LABEL_SOURCE_TRANSCRIPT = "source_transcript"
# Optional: descriptions of images the user uploaded as references. The
# narration head decides WHICH uploaded image locks WHICH recurring subject
# (reference_image_index); the illustration stage then anchors to the file.
INPUT_LABEL_REFERENCE_IMAGES = "reference_images"
