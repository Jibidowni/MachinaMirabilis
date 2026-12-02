"""Original author evaluation prompts, without judging instructions or answers."""

import json
from pathlib import Path

PROMPTS_FILE = Path(__file__).resolve().parent / "prompts.json"
TASKS = {
    "photoelectric": "photoelectric_effect_main",
    "uv": "uv_catastrophe_main",
    "elevator": "gr_main_elevator_light",
    "free-fall": "gr_free_fall_equivalence",
    "light-beam": "sr_frozen_light",
    "speed-limit": "sr_approaching_c",
    "train": "sr_train_lightning",
    "aether": "sr_michelson_morley",
}


def get_prompt(task):
    tasks = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    for entry in tasks:
        if entry["id"] == TASKS[task]:
            return "\n".join(entry["prompt_lines"])
    raise ValueError(f"Missing task {TASKS[task]} in {PROMPTS_FILE.name}")
