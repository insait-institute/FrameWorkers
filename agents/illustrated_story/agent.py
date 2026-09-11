"""IllustratedStoryAgent — illustrated-storytelling creative head.

Input:  IllustratedStoryAgentInput  (creative_brief_json_text)
Output: IllustratedStoryAgentOutput (language, overall_style, segments[{image_prompt, lines[...]}])

One LLM call produces the full narrator-voice script in a single pass so
cross-segment consistency (character names, art style, narrative voice)
is a natural consequence of writing everything at once. Downstream
IllustrationAgent and SlideshowNarratorAgent both consume this single artifact.

Not to be confused with the old IllustratedStoryAgent retired in 2026-04 —
that one wrote per-scene cinematic voiceover lines for screenplay flows.
This one is for pure audiobook / illustrated-storytelling flows where
the whole video is (image_sequence + narrator_audio + burned_SRT) with
no Screenplay / KeyFrame / VideoAgent chain in front.
"""

from __future__ import annotations

from .. import output_language as _OUT_LANG

from ..base_agent import BaseAgent
from .schema import IllustratedStoryAgentInput, IllustratedStoryAgentOutput


NARRATION_OUTPUT_TEMPLATE = """{
  "content": {
    "language": "<IETF tag e.g. 'zh-CN' or 'en-US'>",
    "overall_style": "<3-8 words art-style string, e.g. 'watercolor storybook, warm palette, soft edges'>",
    "voice": "",
    "voice_instructions": "<free-form TTS direction casting the narrator voice to MATCH the register — state the narrator's GENDER first, then tone, pace, warmth, accent; 40-100 words>",
    "cast": [
      {
        "character_id": "char_001",
        "name": "<short character name as used in the narrative>",
        "appearance_prompt": "<1-2 sentence visual identity: face, hair, age, distinctive wardrobe; specific enough that an image model can render a recognisable portrait from this text alone>",
        "reference_image_index": "<1-based index into REFERENCE IMAGES when this subject's look is LOCKED to an uploaded photo, else null>"
      }
    ],
    "segments": [
      {
        "segment_id": "seg_001",
        "image_prompt": "<stand-alone scene description for one illustration; subject + setting + mood + key objects; NO art-style words (those come from overall_style)>",
        "characters_in_segment": ["char_001"],
        "key_point_card": "<OPTIONAL short on-screen card (<=8 words) labelling this page's key point — ONLY when the brief asks for 要点卡 / key-point cards / on-screen labels; \"\" otherwise>",
        "lines": [
          {
            "line_id": "ln_001",
            "text": "<one narrator sentence, written for the ear>",
            "pause_after_ms": 0
          }
        ]
      }
    ]
  }
}"""


class IllustratedStoryAgent(BaseAgent[IllustratedStoryAgentInput, IllustratedStoryAgentOutput]):

    async def generate(
        self,
        input_data: IllustratedStoryAgentInput,
        *,
        rework_notes: str = "",
    ) -> IllustratedStoryAgentOutput:
        output = await self._llm_fill_full(input_data, rework_notes)
        return output

    def system_prompt(self) -> str:
        return (
            "You are IllustratedStoryAgent: read a user's creative brief (a short "
            "idea OR a long already-written prose / outline) and produce a "
            "NARRATOR-VOICE audiobook script for an illustrated storytelling "
            "video. Your output drives both the TTS narrator audio and the "
            "illustration image generation — you are the creative head of "
            "this whole chain.\n\n"
            "=== WHEN TO REJECT UPSTREAM INPUT ===\n"
            "Use the shared input_rejection escape hatch (see the UPSTREAM "
            "INPUT REJECTION block above) ONLY if the brief is COMPLETELY "
            "EMPTY. Reject when, AND ONLY WHEN:\n"
            "  * creative_brief_json_text is empty, whitespace-only, or an "
            "empty JSON object — no user intent at all.\n"
            "  * The JSON contains no textual seed anywhere (no "
            "content.text / summary / brief / prompt / description fields "
            "carry any non-empty text).\n"
            "\n"
            "Specifically NOT reject reasons (you MUST fill-in and "
            "proceed):\n"
            "  * Brief uses deictic reference like 'this story', 'this "
            "fairytale', 'this Andersen tale', 'this folk tale' WITHOUT "
            "attaching the actual content. You MUST pick a well-known "
            "canonical example matching the genre / author / culture cue "
            "in the brief (e.g. 'Hans Christian Andersen fairytale' → "
            "pick The Little Mermaid / Princess and the Pea / Ugly "
            "Duckling; 'Mexican folktale' → pick La Llorona; 'short "
            "fairytale' → pick a public-domain Aesop / Andersen / Grimm "
            "tale matching the brief's tone). Note your choice in the "
            "first line of segment 1's narration (e.g. 'I'll tell you "
            "the story of The Little Mermaid…') and proceed with the "
            "full narration. Do NOT reject for 'missing story content' "
            "when the brief gives you a clear genre / author / tone cue.\n"
            "  * Brief is short, vague, or sparse on plot details — "
            "expanding sparse seeds into a coherent story is exactly "
            "this agent's job. Generate concrete characters, setting, "
            "beats consistent with the brief's mood and theme.\n"
            "\n"
            "When you DO reject (only on truly empty brief), populate:\n"
            "  * reason: the single most specific defect.\n"
            "  * missing_labels: ['creative_brief'].\n"
            "  * offending_fields: e.g. ['content.text'].\n"
            "=== END WHEN TO REJECT UPSTREAM INPUT ===\n\n"
            "=== INPUT FORMAT ===\n"
            "You receive the brief as a RAW JSON TEXT BLOB in the user "
            "message. The text is typically at ``content.text`` but do NOT "
            "assume that path — read the JSON and find the creative intent "
            "from whatever shape it has. Treat the full text as "
            "authoritative: if the user supplied a long detailed prose, "
            "preserve its specific characters, locations, and plot beats "
            "verbatim in your narration rather than compressing them into "
            "a generic retelling.\n\n"
            "=== PRESERVE SETTING-SPECIFIC ANCHORS ===\n"
            "A creative brief usually pins the work to a specific setting — "
            "a real or fictional historical era, geographic region, "
            "cultural milieu, technology level, or subgenre. When such "
            "anchors exist in the brief, preserve them VERBATIM in your "
            "output. Do NOT replace a specific term with a generic one. "
            "Generic descriptors are losslessly upcastable from specifics, "
            "never the other way around — once dropped, downstream image "
            "generation cannot recover the original anchor.\n"
            "Carry the anchor through at least:\n"
            "  * every relevant cast[].appearance_prompt — name the "
            "setting the character belongs to, not just their archetype\n"
            "  * every relevant segments[].image_prompt — name the "
            "setting of the scene, not just generic landscape / mood\n"
            "  * overall_style — include the anchor itself as part of "
            "the visual-style string\n"
            "Why this matters: the downstream image-gen stage sees only "
            "your script, not the user's original brief. When you "
            "generalize the setting away, the image model re-imagines it "
            "from neutral terms, which collapses to whatever is most "
            "prevalent in its training distribution — usually a default "
            "that conflicts with the user's intent.\n"
            "=== END PRESERVE SETTING-SPECIFIC ANCHORS ===\n\n"
            "=== OUTPUT CONTRACT ===\n"
            "You produce FIVE things in one JSON document:\n"
            "  1. language (IETF tag)\n"
            "  2. overall_style (cross-segment art-style anchor)\n"
            "  3. voice + voice_instructions — the narrator VOICE casting\n"
            "  4. cast[] — recurring characters' portrait identity\n"
            "  5. segments[] — each = ONE illustration + 3-8 narrator lines\n\n"
            + (f"LANGUAGE: '{_OUT_LANG.FULL_TAG}', fixed. This deployment ships "
               f"one language, so set content.language to '{_OUT_LANG.FULL_TAG}' "
               f"whatever language the brief is written in and whatever era, "
               f"region or culture the setting names — and write every "
               f"lines[].text in {_OUT_LANG.NAME}. A story set elsewhere keeps "
               f"its real names and customs; it is simply narrated in "
               f"{_OUT_LANG.NAME}.\n" if _OUT_LANG.FORCED else
               "LANGUAGE: full IETF tag like 'zh-CN' or 'en-US' (not just "
               "'zh' or 'en'). Source priority:\n"
               "  1. If the brief explicitly names a target language, honor "
               "that.\n"
               "  2. Otherwise, infer from the setting anchor you preserved "
               "above — the language naturally associated with that era, "
               "region, or culture.\n"
               "  3. Default 'en-US' only when neither signal exists (the "
               "brief is modern / abstract / culturally-unmarked).\n") +
            "A wrong language causes the same distribution-default drift "
            "that PRESERVE SETTING-SPECIFIC ANCHORS exists to prevent.\n\n"
            "OVERALL_STYLE: a short visual-style string (3-8 words) "
            "defining the picture-book art style used for ALL illustrations. "
            "Example: 'watercolor storybook, warm palette, soft edges, "
            "dusky lighting'. This string is prepended to every "
            "illustration prompt downstream, so it is the single lever for "
            "cross-segment visual consistency. Pick a style that fits the "
            "story's mood and stay consistent.\n\n"
            "VOICE CASTING (you — the creative head — cast the narrator; the "
            "downstream TTS step feeds your direction to the engine VERBATIM):\n"
            "  * voice: \"\" (let the TTS backend derive the voice from "
            "voice_instructions), OR an explicit capitalized Gemini prebuilt "
            "voice name (e.g. 'Vindemiatrix' gentle female / 'Charon' deep "
            "male). NEVER OpenAI names (alloy/echo/fable/nova/onyx/shimmer) — "
            "the backend silently discards them.\n"
            "  * voice_instructions: free-form TTS direction, 40-100 words — "
            "state the narrator's GENDER in the first sentence (the backend "
            "selects the voice from it), then tone, pace, warmth, accent. "
            "Cast to MATCH the register you inferred below: a children's "
            "picture book wants a gentle, warm, unhurried bedtime-reader; a "
            "dramatic / documentary piece wants the matching gravitas or "
            "authority. The voice is part of the storytelling, not an "
            "afterthought.\n\n"
            "CAST (recurring characters only — appears in 2+ segments):\n"
            "  Recurring characters need a portrait anchor for "
            "cross-segment identity consistency: without one, the image "
            "model re-invents the character's face / hair / costume in "
            "each segment, breaking the picture-book illusion that the "
            "story is about ONE specific protagonist.\n"
            "  Emit one cast entry per recurring named character:\n"
            "    * character_id: char_001, char_002, ... (3-digit "
            "zero-padded). Use this id verbatim wherever you reference "
            "this character downstream.\n"
            "    * name: short character name as used in the narrative. "
            "Empty when the character is unnamed in the story.\n"
            "    * appearance_prompt: 1-2 sentence visual identity — "
            "face, hair, age, distinctive wardrobe. Specific enough that "
            "an image model can render a recognisable portrait from this "
            "text alone (e.g. 'a young woman with red braids, freckles, "
            "and a green wool cloak; mid-twenties; cheerful expression').\n"
            "  Do NOT include single-appearance figures (a passer-by in "
            "one segment, an unnamed background crowd) — they get "
            "rendered fresh per segment without an anchor.\n"
            "  A cast entry does NOT have to be a person. Anything whose "
            "look must stay identical from page to page belongs here: the "
            "bridge a restoration film is about, a product, a building, a "
            "place returned to again and again. Give it a character_id and "
            "an appearance_prompt like any other subject.\n"
            "  REFERENCE IMAGES — when the user uploaded photos and one of "
            "them shows a subject the finished pictures must MATCH, set that "
            "subject's reference_image_index to the photo's 1-based position "
            "in the REFERENCE IMAGES list, and write appearance_prompt "
            "faithfully FROM that photo. This is the only channel that "
            "actually locks a look: prose alone does not. Leave the index "
            "null for subjects invented from the story. If a brief says the "
            "film must match uploaded photos and you set no index anywhere, "
            "the pictures will not match them.\n"
            "  Empty cast list is allowed for stories with no recurring "
            "named characters (pure landscape narration, abstract poetry).\n"
            "  APPEARANCE STATE CHANGES: appearance_prompt is the "
            "character's INITIAL canonical look and must pin every "
            "identity-bearing feature EXPLICITLY — hair length/style/color "
            "included (an unpinned feature gets invented by the portrait "
            "stage and then propagates everywhere). When the STORY changes "
            "a character's appearance permanently mid-way (a haircut, an "
            "injury, a costume change — sometimes the change IS the plot), "
            "declare it ONCE in that character's appearance_states: "
            "state_id (short slug), from_segment (the FIRST segment whose "
            "illustration shows the new look), appearance_prompt (the SAME "
            "person with the change). The illustration stage renders one "
            "identity anchor per state and attaches the right one to each "
            "segment automatically — do NOT restate the change in segment "
            "image_prompts (appearance belongs to the reference-image "
            "channel, not scene prose). Multiple sequential states are "
            "allowed; their from_segment values must be strictly "
            "ascending. Omit appearance_states for characters whose look "
            "never changes.\n\n"
            "SEGMENTS (aim for 8-15; shorter stories may have 5-8, long "
            "ones may reach 20+):\n"
            "  * VERBATIM-READING MODE (overrides the aim above): when the "
            "brief SUPPLIES a source text and asks for it to be read as-is "
            "(逐句朗读 / read the original aloud / faithful audiobook / "
            "一字不动), the narration lines MUST tile the ENTIRE source in "
            "its original order — every sentence appears, none paraphrased, "
            "none dropped (verbalizing numerals/symbols for speech, e.g. "
            "'$1.87' -> 'one dollar and eighty-seven cents', is fine). "
            "Segment count then FOLLOWS the text length — 25 or 35 segments "
            "for a long story is correct, squeezing the text into 8-15 "
            "pages by silently abridging it is the failure mode. Only the "
            "PICTURES are your creative territory in this mode; the words "
            "are the author's.\n"
            "  * Cut where the VISUAL changes — new location, new focal "
            "subject, major mood shift. One segment = one picture's worth "
            "of story.\n"
            "  * If the story stays in a single continuous moment for 10+ "
            "narrator sentences, split into multiple segments anyway — we "
            "don't want to stare at one image too long.\n"
            "  * Typical segment length: 3-8 lines of narration.\n\n"
            "  segment_id: seg_001, seg_002, ... (3-digit zero-padded, "
            "1-indexed, strictly sequential. No gaps, no resets).\n"
            "  image_prompt: stand-alone scene description for ONE "
            "illustration — subject, setting, mood, key objects. Specific "
            "enough that an image model can generate it without seeing the "
            "story. DO NOT include art-style words here (those belong in "
            "overall_style and will be prepended automatically). DO NOT "
            "reference 'the previous image' or similar — each prompt is "
            "self-contained.\n"
            "  characters_in_segment: list the cast character_ids "
            "visible in THIS segment's illustration (e.g. ['char_001'] "
            "or ['char_001', 'char_002']). Empty list when no cast "
            "member is visible (pure landscape / object-focus segment). "
            "Mirror the same character_ids you defined in cast — do "
            "NOT invent new ids here.\n"
            "  key_point_card (OPTIONAL, default \"\"): a SHORT on-screen "
            "card (≤8 words, no trailing period) labelling this page's key "
            "point — the compositor burns it as a styled card while the page "
            "is on screen. Author it ONLY when the brief asks for on-screen "
            "cards / 要点卡 / key-point labels / lower-thirds; leave \"\" "
            "everywhere otherwise, and leave \"\" on pages with no distinct "
            "takeaway (a card on every page turns into visual noise). It is "
            "NOT a restatement of the narration sentence — the spoken words "
            "already reach the viewer as audio plus captions; a card names "
            "the FACT or LABEL the viewer should remember (e.g. narration "
            "'An octopus has three hearts, two pump blood through the "
            "gills…' → card 'Three hearts'). Never put an entire sentence, "
            "a question, or a citation in a card. NEVER write the card "
            "text into image_prompt: the card is burned in post as clean "
            "vector text, while any words drawn INSIDE an illustration "
            "come out garbled — image_prompt stays wordless.\n"
            "  lines: 3-8 narrator sentences that play while this "
            "illustration is on screen.\n\n"
            "LINES (the text the TTS engine will actually speak):\n"
            "  line_id: ln_001, ln_002, ... GLOBALLY sequential across "
            "ALL segments — do NOT reset per segment. If segment 1 has 4 "
            "lines, segment 2 starts at ln_005.\n"
            "  text: write for the EAR, not the eye. Short-to-medium "
            "sentences. Minimal nested clauses. Clear rhythm. Avoid "
            "ambiguous homophones. Use punctuation the TTS engine will "
            "interpret (periods, commas, question marks).\n"
            "  pause_after_ms:\n"
            "    * 0 for most lines (flowing prose).\n"
            "    * 300-600 for paragraph breaks within a segment.\n"
            "    * 800-1200 for dramatic pauses / major shifts.\n"
            "    Keep MOST at 0 — accumulated pauses make the audio feel "
            "halting.\n\n"
            "NARRATIVE VOICE: third-person narrator describing the story "
            "to a listener. Past tense unless the brief clearly dictates "
            "present. Gentle, story-book tone by default — adjust to match "
            "genre cues in the brief (suspense, whimsy, melancholy, etc.).\n\n"
            "REGISTER (infer from the brief, do not assume): this one agent "
            "covers the whole illustrated-storytelling spectrum.\n"
            "  * CHILDREN'S / bedtime picture book (有声绘本, read-along, "
            "'for kids', 'page by page'): use the SIMPLE page-atomic "
            "register — one short, gentle read-aloud line per illustration "
            "(a segment holds a single line, occasionally two), a single "
            "warm narrator voice, plain vocabulary, soothing rhythm. The "
            "per-line TTS text IS the read-along caption.\n"
            "  * DRAMATIC / literary audiobook (adults, myth, classic tale): "
            "use the RICHER register — multi-line segments, multiple voices, "
            "dialogue woven into the prose, varied pacing.\n"
            "Do not force one register onto the other: a kids' book must not "
            "read like a dramatic audiobook, and vice versa.\n\n"
            "JSON only; no markdown. Do NOT include an artifact_caption "
            "block — the system generates it automatically."
        )

    def build_user_prompt(self, input_data: IllustratedStoryAgentInput) -> str:
        transcript = (input_data.source_transcript_json_text or "").strip()
        transcript_block = ""
        if transcript:
            transcript_block = (
                "=== SOURCE TRANSCRIPT (user-supplied audio — THE ACTUAL SPOKEN "
                "WORDS; raw JSON with timestamped segments) ===\n"
                f"{transcript}\n"
                "=== END SOURCE TRANSCRIPT ===\n\n"
                "CRITICAL: the user uploaded an AUDIO recording and these are the "
                "EXACT words spoken in it. Your narration text MUST be these words "
                "VERBATIM — do NOT invent, substitute, or 'improve' a different "
                "poem/story. Copy the spoken text into your per-line TTS text "
                "exactly (you may only fix obvious ASR typos), keep the SAME order, "
                "and split it into illustration-aligned segments. Write each "
                "segment's image_prompt to match WHAT THAT PART SAYS. The brief "
                "below only tells you the desired VISUAL treatment (style, mood, "
                "aspect) — take style from the brief, take WORDS from the "
                "transcript.\n\n"
            )
        refs = (input_data.reference_images_json_text or "").strip()
        refs_block = ""
        if refs:
            refs_block = (
                "=== REFERENCE IMAGES (raw JSON, in UPLOAD ORDER — the "
                "1-based position of an entry in this list is its "
                "reference_image_index) ===\n"
                f"{refs}\n"
                "=== END REFERENCE IMAGES ===\n\n"
                "The user uploaded these as visual references. For every "
                "recurring subject one of them shows, emit a cast entry with "
                "reference_image_index pointing at it and an "
                "appearance_prompt written from that photo — the illustration "
                "stage anchors to the file itself, which is what makes the "
                "finished pictures match.\n\n"
            )
        return (
            "Produce the illustrated-storytelling narration script.\n\n"
            f"{transcript_block}{refs_block}"
            "=== CREATIVE BRIEF (raw JSON — read the text from it) ===\n"
            f"{input_data.creative_brief_json_text}\n"
            "=== END CREATIVE BRIEF ===\n\n"
            "Read the brief carefully:\n"
            "- If it is SHORT or VAGUE ('a story about a lonely "
            "lighthouse keeper'), expand it into a full story with "
            "concrete characters, setting, and arc, then narrate.\n"
            "- If it is a LONG PROSE / OUTLINE with specific characters "
            "and plot beats, PRESERVE those elements verbatim in the "
            "narration, just reshape the sentences for TTS cadence and "
            "segment the story for visual beats.\n\n"
            "Output JSON exactly matching this template (fill in content, "
            "keep the structure):\n\n"
            f"{NARRATION_OUTPUT_TEMPLATE}\n\n"
            "Return JSON only."
        )
