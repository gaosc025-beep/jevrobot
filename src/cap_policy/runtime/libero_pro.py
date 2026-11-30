"""Pinned LIBERO-PRO resources, kept separate from the original benchmark."""
from __future__ import annotations

import json
import os
import sys

from cap_policy import PACKAGE_ROOT, PROJECT_ROOT

REVISION = "eafdb809426b13153aa1e4c42d6601844217dfec"
DATA_REVISION = "3a33dc4cfbea7ff5eac6764e9c557500972b6259"
DATA_REPOSITORY = "zhouxueyang/LIBERO-Pro"
PROFILE = "libero-pro-modern-1"
SOURCE_ROOT = PROJECT_ROOT / "external_tools/source/LIBERO-PRO"
RESOURCE_ROOT = SOURCE_ROOT / "libero/libero"
CATALOG_PATH = PACKAGE_ROOT / "assets/libero_pro_catalog.json"
CALIBRATION_PATH = PACKAGE_ROOT / "assets/libero_pro_calibration.json"
BASE_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PERTURBATIONS = {"swap": "Position", "object": "Object", "lan": "Language", "task": "Task"}
SUITE_MAP = {
    f"libero_pro_{base.removeprefix('libero_')}_{kind}": (base, kind)
    for base in BASE_SUITES for kind in PERTURBATIONS
}
SUITES = tuple(SUITE_MAP)


def tasks():
    if not CATALOG_PATH.exists():
        return []
    from cap_policy.runtime.libero_benchmark import evaluation_step_limit, resources_available

    entries = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["tasks"]
    if resources_available():
        for task in entries:
            task["max_steps"] = evaluation_step_limit(task["base_suite"])
    return entries


def prepare_import():
    marker = SOURCE_ROOT / ".cap_policy_install.json"
    if not marker.exists():
        raise RuntimeError("LIBERO-PRO is not installed; run .venv/bin/python scripts/setup_libero_pro.py")
    installed = json.loads(marker.read_text(encoding="utf-8"))
    if any(installed.get(key) != value for key, value in {
        "revision": REVISION, "data_revision": DATA_REVISION, "profile": PROFILE,
    }.items()):
        raise RuntimeError("LIBERO-PRO installation version mismatch; rerun scripts/setup_libero_pro.py")
    config_dir = PROJECT_ROOT / "benchmarks/local/libero_pro_config"
    if not (config_dir / "config.yaml").is_file():
        raise RuntimeError("LIBERO-PRO configuration is missing; rerun scripts/setup_libero_pro.py")
    loaded = sys.modules.get("libero.libero")
    if loaded is not None and not str(loaded.__file__).startswith(str(SOURCE_ROOT) + os.sep):
        raise RuntimeError("LIBERO and LIBERO-PRO require separate worker processes")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
