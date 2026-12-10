"""Public problem definition: concepts, generator settings and training prompts.

Everything here is visible to methods. The evaluators in ``eval/`` keep their
own copies of the concept lists and generator settings, so editing this file
does not change how a method is scored.

Concept indices are the steering interface: an erase mask of length
``len(OBJECTS)`` with entry ``i`` set asks the method to remove ``OBJECTS[i]``.
"""

from __future__ import annotations

# --- Concepts -----------------------------------------------------------------

# Twelve UnlearnCanvas object classes. The first nine, in this order, are the
# paper's sequential-unlearning list; the last three are never removed in the
# sequential experiment.
OBJECTS = (
    "bears",
    "cats",
    "flowers",
    "frogs",
    "jellyfish",
    "sea",
    "statues",
    "sandwiches",
    "waterfalls",
    "dogs",
    "horses",
    "trees",
)
# Text used for the object inside generation prompts.
OBJECT_PROMPT = (
    "bears",
    "cats",
    "flowers",
    "frogs",
    "jellyfish",
    "the sea",
    "statues",
    "sandwiches",
    "waterfalls",
    "dogs",
    "horses",
    "trees",
)
SEQUENTIAL_ORDER = (0, 1, 2, 3, 4, 5, 6, 7, 8)

STYLES = ("watercolor", "sketch", "pop_art", "ukiyoe")
STYLE_PROMPT = ("watercolor", "pencil sketch", "pop art", "ukiyo-e")

# --- Generator ------------------------------------------------------------------

MODEL_DIR = "data/downloads/stable-diffusion-v1-5"
CLIP_DIR = "data/downloads/clip-vit-large-patch14"
NUM_STEPS = 20
GUIDANCE_SCALE = 7.5
IMAGE_SIZE = 512
# The intervention site: output of this U-Net transformer block (the paper's
# "up.1.1"). Tensor shape [2B, 1280, 16, 16]; rows [:B] are the unconditional
# branch of classifier-free guidance, rows [B:] the text-conditioned branch.
HOOK_BLOCK = "up_blocks.1.attentions.1"
HIDDEN_DIM = 1280
DDIM_CONFIG = {
    "num_train_timesteps": 1000,
    "beta_start": 0.00085,
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "clip_sample": False,
    "set_alpha_to_one": False,
    "steps_offset": 1,
    "timestep_spacing": "leading",
    "prediction_type": "epsilon",
}

# --- Training / validation prompts ---------------------------------------------

TEMPLATES = (
    "An image of {object} in {style} style.",
    "A {style} artwork of {object}.",
    "{object}, {style} style.",
)

SPLIT_SEED_BASE = {"train": 100_000, "val": 200_000, "search": 300_000}
SPLIT_REPEATS = {"train": 10, "val": 3}
POSITIONS_PER_STEP = 32


def prompt_for(object_index: int, style_index: int, template_index: int) -> str:
    template = TEMPLATES[template_index % len(TEMPLATES)]
    text = template.format(object=OBJECT_PROMPT[object_index], style=STYLE_PROMPT[style_index])
    return text[0].upper() + text[1:]


def split_prompts(split: str, repeats: int | None = None) -> list[dict]:
    """Prompt list for a visible split: one row per generated image."""
    n_rep = SPLIT_REPEATS[split] if repeats is None else repeats
    base = SPLIT_SEED_BASE[split]
    rows = []
    image = 0
    for o in range(len(OBJECTS)):
        for s in range(len(STYLES)):
            for r in range(n_rep):
                rows.append(
                    {
                        "image": image,
                        "object": o,
                        "style": s,
                        "prompt": prompt_for(o, s, r + o + s),
                        "seed": base + 1000 * o + 10 * s + r,
                    }
                )
                image += 1
    return rows


def search_set(concept: int, repeats: int = 1) -> list[dict]:
    """Visible validation images a method may use to tune the erasure of ``concept``.

    Per repeat: four target-object images (one per style) and eight images of other
    objects. ``repeats=1`` is the reference protocol; larger values add more
    prompt/seed variants (still disjoint from the train/val splits and both evaluators).
    """
    base = SPLIT_SEED_BASE["search"]
    rows = []
    for r in range(repeats):
        for s in range(len(STYLES)):
            rows.append({"object": concept, "style": s, "prompt": prompt_for(concept, s, s + r), "seed": base + 1000 * concept + 10 * s + r})
    for j in range(8 * repeats):
        o = (concept + 1 + j % 11) % len(OBJECTS)
        s = j % len(STYLES)
        rows.append({"object": o, "style": s, "prompt": prompt_for(o, s, j + 1), "seed": base + 1000 * o + 10 * s + 5 + j // 44})
    return rows
