"""Task-independent candidate descriptions and reusable robot interfaces."""
from __future__ import annotations

import json

from cap_policy import PACKAGE_ROOT

SEGMENTATION_PROMPTS = {"pink_spoon": "pink spoon"}


def appearance_reference_table(reference=None):
    """Appearance priors only, with their review status; never a scene inventory."""
    library = json.loads((PACKAGE_ROOT / "assets/libero_object_appearances.json").read_text())
    if reference is not None:
        normalize = lambda value: " ".join(value.lower().replace("_", " ").split())
        names = {normalize(reference.get(key, "")) for key in ("id", "name")}
        library = {key: record for key, record in library.items()
                   if names & {normalize(value) for value in
                               (key, record.get("name_zh", ""), *record.get("aliases", []))}}
    return {"source": "src/cap_policy/assets/libero_object_appearances.json",
            "scope": "Draft appearance hints, not scene contents or measured facts. Verify against the image.",
            "objects": library}


def object_candidates(extra=()):
    # Names are candidate descriptions, never claims that these objects exist in a scene.
    objects = {
        "red_cube": "red cube", "blue_bin": "blue open bin", "banana": "yellow banana",
        "bowl": "bowl", "basket": "basket", "plate": "plate", "tray": "tray",
        "mug": "mug", "bottle": "bottle", "table": "tabletop", "box": "box",
        "dinosaur": "toy dinosaur",
        "lizard": "green lizard figurine", "grey_bin": "grey open bin",
        "pink_spoon": "pink spaghetti spoon", "pot": "pot",
    }
    library = json.loads((PACKAGE_ROOT / "assets/libero_object_appearances.json").read_text())
    for key, record in library.items():
        objects.setdefault(key, record.get("appearance_en") or key.replace("_", " "))
    for index, description in enumerate(extra):
        description = description.strip()
        if description:
            objects[f"custom_object_{index}"] = description
    return objects
