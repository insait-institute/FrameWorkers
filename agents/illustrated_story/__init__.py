"""IllustratedStoryAgent — storytelling creative head.

Takes a creative brief (brief or prose) and produces a narrator-voice
audiobook script split into illustration-aligned segments. Output drives
both IllustrationAgent (per-segment image prompt + global style anchor)
and SlideshowNarratorAgent (per-line TTS text + pause hints).
"""
