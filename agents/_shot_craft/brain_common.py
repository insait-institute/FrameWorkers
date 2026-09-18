"""Shared fragments for the 6 'brain' sub_agents — story / travelogue / explainer /
adaptation / news_broadcast / advertisement. They all emit ``story.schema.StoryOutput``.

Their genre-specific CRAFT sections and per-field DESCRIPTIONS legitimately differ
(that is the point of having separate brains), so this module does NOT try to share
the whole system prompt. It holds only the fragments that are truly IDENTICAL across
all six, so they can't silently drift — edit here once, all six pick it up.

DRIFT GUARD (the subtitle_language / on_screen drift came from each brain hand-listing
its fields): when you add a field to StoryOutput / Character / Location / Prop, update
``BRAIN_FIELD_CHECKLIST`` and make sure every brain's JSON skeleton covers it.
"""
from __future__ import annotations

import math
import os

from ..output_language import OUTPUT_LANGUAGE_RULE  # noqa: F401  (re-exported)
from .categories import CATEGORY_DEFINITIONS, ShotCategory

# The valid ShotCategory values, rendered for a prompt's "Valid ShotCategory values"
# block. Identical in all six brains (was hand-copied as a local `_CATEGORY_LIST`).
# Each value carries its one-line definition: the bare names alone made the LLM
# guess by surface meaning (``action_fight`` landed on 14/16 gentle stories in the
# 2026-09-09 booth audit).
CATEGORY_LIST = "\n".join(
    f"  - {c.value} — {CATEGORY_DEFINITIONS[c]}" for c in ShotCategory
)

# Panel ``dialogue`` is spoken by the video model inside that panel's window, so
# a line is a SPEAKING budget exactly like a ``VO:`` note. The 2026-09-09 audit
# found 15s shots carrying four lines (~85 CJK chars ≈ 19s of speech): the
# model rushes, or the last line spills / is dropped. Stated here for the brains
# that write dialogue; ``brain_evaluator`` measures it and sends overfill to
# rework (producer obligation + evaluator, no silent trimming downstream).
DIALOGUE_SPEAKING_BUDGET = (
    "DIALOGUE SPEAKING BUDGET — a panel's `dialogue` must be speakable inside that "
    "panel's own time_range at an unhurried pace: about 4.5 characters per second "
    "for CJK, about 2.5 words per second for alphabetic languages (a 3s panel holds "
    "~13 characters / ~7 words; a 4s panel ~18 / ~10). A whole 15s shot should carry "
    "no more than ~65 characters / ~37 words of dialogue in total. Count before you "
    "commit: fewer, shorter lines with room to breathe beat more lines — if a beat "
    "needs more words, give its panel more seconds or move the line to another panel."
)

# The trailing instruction every brain's schema block ends with (identical text).
OUTPUT_JSON_ONLY = (
    "Output ONE JSON object exactly matching this schema "
    "(no prose, no code fences, no trailing commas):"
)

# A shot's window is a SPEAKING budget, not just a picture length. Shared by
# every brain that authors ``VO:`` notes: the downstream narration step voices
# those words as written, so words that cannot be said inside the shot are
# words that get rushed, cut, or spill into the next shot. Overfilling is how a
# user's verified script silently loses a figure (topic 16: 74 words of script
# assigned to one 15s shot came back as a paraphrase with the pressure number
# dropped).
VO_SPEAKING_BUDGET = (
    "SPEAKING BUDGET — a shot's ``VO:`` notes must be SPEAKABLE within that "
    "shot's duration_s at an unhurried read: about 2.5 words per second for "
    "alphabetic languages (~37 words in a 15s shot) or about 4.5 characters "
    "per second for CJK (~65 characters in a 15s shot). Count before you "
    "commit. The narration step speaks these lines AS WRITTEN — it will not "
    "shorten them for you. If the material needs more words than the shots "
    "you have, that means MORE SHOTS, never faster speech; if the user "
    "supplied a script to be used verbatim, split it across shots at natural "
    "sentence boundaries so every shot's share fits its own window, and add "
    "shots until the whole script is placed. Never drop or compress a "
    "supplied fact to make it fit."
)

# When the user hands in the audio, the audio — not the brief's round number —
# is the runtime. Topic 22 asked for "a 30-second ad" AND "lock the length to my
# audio", and the supplied narration ran 34s: planned as 2x15s, the film cut the
# closing line off. The measured length travels on the audio-intake payload as
# ``duration_s``, so the planner can read it instead of hearing the file.
SUPPLIED_AUDIO_RUNTIME = (
    "SUPPLIED AUDIO SETS THE RUNTIME — if the inputs include a user-supplied "
    "SPEECH track (their own narration / recording / podcast, as opposed to a "
    "music bed), the film must be at least as long as that track: read its "
    "measured ``duration_s`` from the audio-intake payload and choose the shot "
    "count so total duration COVERS it (ceil(duration_s / 15), and one extra "
    "shot only if the tail genuinely needs the picture). A round number in the "
    "brief ('a 30-second ad') is the user's estimate of their own audio; when "
    "the two disagree, the audio wins — a film shorter than the supplied "
    "narration simply cuts the end of it off."
)

# Runtime target comes FIRST. The brains used to say "shot count is decided by
# narrative density, not runtime — pick the smallest count", with a table that
# sent every one-line booth brief to 3 shots x 15s = 45s (31 of 32 runs), while
# the same prompt's headline promised "1-2 min". Density now only decides what
# each shot covers; the count is ceil(target / clip). Both knobs are the ones the
# render stage already honours (FW_CLIP_DURATION_SEC pins the clip length).
def _target_runtime_rule() -> str:
    target = float(os.getenv("FW_STORY_TARGET_RUNTIME_SEC", "60") or 60)
    clip = float(os.getenv("FW_CLIP_DURATION_SEC", "15") or 15)
    n = max(1, math.ceil(target / clip - 1e-9))
    return (
        f"RUNTIME TARGET FIRST — the finished film should run about {target:g}s, so plan "
        f"EXACTLY {n} shots of {clip:g}s ({n} x {clip:g}s = {n * clip:g}s). The count is "
        f"fixed by the runtime; content density only decides WHAT each shot covers. Only two "
        f"things change the count: a runtime the brief itself states (e.g. 'a 20-second ad' "
        f"-> ceil(20/{clip:g}) shots), or user-supplied speech audio (the rule that follows)."
    )


TARGET_RUNTIME_RULE = _target_runtime_rule()

# The stylized-medium menu the ARK/Seedance backend forces on any piece with
# people on camera (it rejects photoreal humans as a real-person privacy risk —
# docs/visual-output-troubleshooting.md E1). One list, shared by all six brains.
# Keep it free of bracketed tokens: a line-initial [BRACKETED] word inside a style string
# truncates the extracted style in keyframe_sheet/materializer's standalone path.
#
# 2026-09-10: this list DEFAULTS to polished 3D CG, reversing the 2026-09-09
# "3D is one option, not the default" wording. That wording aimed at a real
# problem — 13 of 16 sampled booth stories came back 3D and the board looked
# monotonous — but it bought variety with production value, and three
# constraints here make polished 3D the right default:
#   * the deliverable is 480p (854x480). Gouache grain, ink-wash bleed and
#     hand-drawn linework are precisely the information the downscale destroys;
#     the first real booth run (2ef795d9, "painterly 3D … chalky gouache") came
#     back reading as flat 2D illustration. Modelled light and clean silhouettes
#     survive 480p; fine surface texture does not.
#   * Seedance is i2v — it animates the keyframe. Painterly 2D frames boil and
#     warp at the edges under i2v; modelled forms hold.
#   * identity must hold across four shots. Geometric characters re-render
#     consistently; painterly ones drift.
# Variety is NOT abandoned, it moved to where a look actually differentiates:
# palette, hour and register (LOOK_DIVERSITY). A brief that names a medium
# still overrides this default. Terms the image model cannot resolve were
# dropped: "painterly 3D" and "stylized 3D" read as a contradiction and it
# settles them toward flat 2D, which is exactly how 2ef795d9 lost its 3D.
STYLIZED_MEDIUM_MENU = (
    "polished 3D CG animation — THE DEFAULT; reach for it unless THIS story "
    "argues otherwise. Alternatives, each one needing a reason you can point to "
    "in the brief: cel-shaded 3D / 2D anime / hand-drawn cel / watercolour / "
    "gouache picture-book / ink-wash / cut-paper / woodblock print / felt or "
    "clay stop-motion / puppet animation / oil-painted — choose one of these "
    "when the brief names it, or when the subject is inseparable from it (a "
    "Tang-dynasty legend in ink-wash, a toddler bedtime story in gouache). "
    "A muted or hand-made medium is a directorial choice you must earn, never "
    "a way to look serious"
)

# The look actually collapses on palette / light / texture, not on the medium
# word: in a 16-story sample 15 were warm-amber and 14 tactile-grainy, and the
# 2D and stop-motion ones were warm and grainy too. Naming a studio is the other
# half — the image model renders the famous name, so every prompt that borrows
# it renders the same picture. Shared by all six brains.
LOOK_DIVERSITY = (
    "LOOK IS A CHOICE, NOT A DEFAULT — style_anchor's palette, lighting key and "
    "texture must follow from THIS piece's place, hour, season and register. Warm "
    "amber light, soft diffusion and a cosy tactile grain are the "
    "training-distribution default and they arrive uninvited: ask what this piece "
    "actually looks like — noon glare, flat overcast, fluorescent interior, cold "
    "blue dusk, bleached seaside white, wet specular black, hard low sun — and "
    "commit to that instead. Vary the LIGHT and the PALETTE, never the finish: "
    "a cold, bleak or nocturnal piece is still rendered to the same premium "
    "standard as a warm one. And NEVER name a "
    "studio, director or existing film as the style (no 'Pixar-like', no "
    "'Ghibli-esque', no 'Shinkai lighting'): write the concrete visual properties "
    "you actually want, because that is what the image model can render."
)

# A look may vary freely and still has to be EXPENSIVE-LOOKING. The 2026-09-09
# medium / palette rules pushed variety but said nothing about FINISH, and the
# booth's first real run came back reading as cheap flat illustration — the
# user's word was "一般", measured against a brief that had spelled the finish
# out itself ("明亮饱和的卡通 CG"). Naming a studio stays banned (LOOK_DIVERSITY:
# the image model answers a famous name with its average face), so the premium
# register has to be spelled out as renderable properties instead. Orthogonal to
# medium on purpose: ink-wash and stop-motion have a premium tier too.
# Shared by all six brains.
RENDER_QUALITY_FLOOR = (
    "RENDER AT A PREMIUM FINISH — whatever medium and palette you choose, "
    "style_anchor must also state the production values, because the image model "
    "renders the finish you describe and falls back to a flat, cheap one when you "
    "describe none. Spend that finish on the WORLD: motivated key light with "
    "visible bounce and falloff, physically-based materials, subsurface scattering "
    "in wax, glass, liquid and foliage, weathered metal, woven fabric, atmospheric "
    "depth, crisp readable silhouettes, controlled specular highlights, clean "
    "edges. The deliverable is only 854x480, so favour bold shapes and modelled "
    "light over fine surface grain — delicate texture is the first thing the "
    "downscale destroys. This is a floor, not a style: it applies to every medium "
    "on the menu, a bleak nocturne as much as a bright comedy. "
    "SPEND NONE OF IT ON FACIAL REALISM — skin and faces are the one surface that "
    "stays LOW detail. No pores, no blemishes, no fine wrinkle or sweat detail, no "
    "skin subsurface scattering, no individually rendered hairs, no photographic "
    "portrait lighting on a face. Instead: sculpted stylized features, smooth "
    "matte skin reading as a single clean material, hair as shaped masses, "
    "slightly enlarged eyes, clearly non-realistic proportions. This is not a "
    "preference — the video backend REFUSES any reference image whose people read "
    "as real, so a realistic face does not make a shot better, it loses the shot. "
    "Richly rendered world, plainly animated people."
)


# Where a character's identity may be carried. Measured, not guessed
# (2026-09-11): with the quality floor already banning photoreal faces, the
# market sheet still came back with realistic aged men — and the child in the
# same frame came back cartoon. The difference was in look_description, not
# style_anchor: "面容黝黑布满劳作纹路" / "眼角有温和深刻的笑纹" vs the child's
# "圆脸蛋，两颊带着淡淡苹果红". Skin texture written into a character reads as
# an instruction to render skin texture, and it beats a general style rule.
# The brains' own field specs make it worse by leading with "face / hair /
# build" and demanding ">=2 specific sensory markers" — so the markers land on
# the face. This moves them off it. ARK then refused that sheet 12 times out of
# 12, which is a lost shot, so this is a hard constraint, not a preference.
CHARACTER_DETAIL_BUDGET = (
    "CARRY IDENTITY ON CLOTHES, NOT ON SKIN — a character must be "
    "recognisable across shots from things that are not facial realism: "
    "garment shape and colour, a hat, a scarf, an apron, a bag, a carried "
    "object, hair SHAPE and colour, build and posture. In look_description, "
    "NEVER write skin or facial surface detail: no wrinkles, laugh lines, "
    "furrows, crow's feet, pores, blemishes, scars, stubble texture, "
    "weathered or leathery or rough skin, liver spots, calloused or "
    "gnarled hands, visible veins. Age and a hard life are shown by "
    "posture, hair colour, clothing and props — never by writing the skin. "
    "This holds for every character at every age: an old fisherman gets a "
    "patched coat and a stoop, not a face full of lines."
)

# Canonical field set every brain's JSON skeleton must cover — the single place to
# check when the schema changes, so a new field can't be silently dropped by one brain.
BRAIN_FIELD_CHECKLIST = (
    "StoryOutput: title, logline, setting, style_anchor, dialogue_language, "
    "subtitle_language, characters[], props[], locations[], shots[]. "
    "Character: id, role, look_description, voice_description, on_screen, reference_image_index. "
    "Location: id, look_description, reference_image_index. "
    "Prop: id, look_description, reference_image_index. "
    "ShotIntent: shot_id, duration_s, narrative_purpose, primary_location, panels[], notes. "
    "StoryboardPanel: time_range, categories, moment_description, dialogue, characters_present."
)
