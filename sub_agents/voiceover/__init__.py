"""VoiceoverAgent (sub_agents) — per-page TTS voiceover + read-along SRT +
concatenated narrator track for a storybook. Named 'voiceover' (not 'narrator')
to stay distinct from the unrelated sub_agents/narration (ASR-gap video VO)
agent. Consumes a planned StorybookOutput; see agent.py. Mirrors agents/narrator."""
