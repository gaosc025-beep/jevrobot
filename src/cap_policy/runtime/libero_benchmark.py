"""LIBERO resources and catalog. No simulator or training framework at import time."""
from __future__ import annotations

import io
import json
import os
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

from cap_policy import PACKAGE_ROOT, PROJECT_ROOT

SOURCE_ROOT = PROJECT_ROOT / "external_tools/source/LIBERO"
RESOURCE_ROOT = SOURCE_ROOT / "libero/libero"
REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SUITES = ("libero_object", "libero_goal", "libero_spatial", "libero_90", "libero_10")
SUITE_LABELS = {
    "libero_object": "LIBERO-Object",
    "libero_goal": "LIBERO-Goal",
    "libero_spatial": "LIBERO-Spatial",
    "libero_90": "LIBERO-90",
    "libero_10": "LIBERO-Long",
}
CATALOG_PATH = PACKAGE_ROOT / "assets" / "libero_catalog.json"
EVALUATION_CONFIG_PATH = SOURCE_ROOT / "libero/configs/eval/default.yaml"
SUITE_STEP_LIMITS = {"libero_10": 1000}


def evaluation_step_limit(suite: str | None = None) -> int:
    """Use a suite override or the validated pinned benchmark's default budget."""
    import yaml

    if suite and suite.startswith("libero_pro_"):
        from cap_policy.runtime.libero_pro import SUITE_MAP
        suite = SUITE_MAP[suite][0]
    config = yaml.safe_load(EVALUATION_CONFIG_PATH.read_text(encoding="utf-8"))
    limit = config.get("max_steps") if isinstance(config, dict) else None
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"Invalid LIBERO eval.max_steps in {EVALUATION_CONFIG_PATH}")
    return SUITE_STEP_LIMITS.get(suite, limit)


class _NumpyUnpickler(pickle.Unpickler):
    """Official .pruned_init files are torch ZIP containers of NumPy arrays.

    Only NumPy reconstruction globals are required; no torch models/tensors,
    training dependencies, or arbitrary pickle globals are loaded.
    """

    def find_class(self, module, name):
        import codecs
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("_codecs", "encode"): codecs.encode,
        }
        try:
            return allowed[module, name]
        except KeyError as exc:
            raise ValueError(f"Unsupported initial-state pickle global: {module}.{name}") from exc


def load_initial_states(path: Path) -> np.ndarray:
    with zipfile.ZipFile(path) as archive:
        entries = [name for name in archive.namelist() if name.endswith('/data.pkl')]
        if len(entries) != 1:
            raise ValueError("LIBERO initial-state archive requires one data.pkl")
        states = np.asarray(_NumpyUnpickler(io.BytesIO(archive.read(entries[0]))).load())
    if states.ndim != 2 or states.dtype.kind != 'f' or not np.isfinite(states).all():
        raise ValueError("Invalid LIBERO initial states")
    return states


def tasks(*, include_pro: bool = False) -> list[dict]:
    if not CATALOG_PATH.exists():
        return []
    entries = json.loads(CATALOG_PATH.read_text())["tasks"]
    if resources_available():
        limit = evaluation_step_limit()
        for task in entries:
            task["max_steps"] = SUITE_STEP_LIMITS.get(task["suite"], limit)
    if include_pro:
        from cap_policy.runtime.libero_pro import tasks as pro_tasks
        entries.extend(pro_tasks())
    return entries


def resources_available() -> bool:
    return (SOURCE_ROOT / ".cap_policy_install.json").exists()


def prepare_import(suite: str | None = None) -> None:
    if suite and suite.startswith("libero_pro_"):
        from cap_policy.runtime.libero_pro import prepare_import as prepare_pro
        prepare_pro()
        return
    if not resources_available():
        raise RuntimeError("LIBERO 尚未安装：运行 python scripts/setup_libero.py")
    installed = json.loads((SOURCE_ROOT / ".cap_policy_install.json").read_text())
    if installed.get("revision") != REVISION or installed.get("profile") != "libero-modern-1":
        raise RuntimeError("LIBERO 安装版本与当前适配器不一致，请重新安装")
    # Keep all generated upstream configuration inside this project.
    config_dir = PROJECT_ROOT / "benchmarks/local/libero_config"
    if not (config_dir / "config.yaml").exists():
        raise RuntimeError("LIBERO 配置缺失，请重新运行 scripts/setup_libero.py")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    loaded = sys.modules.get("libero.libero")
    if loaded is not None and not str(loaded.__file__).startswith(str(SOURCE_ROOT) + os.sep):
        raise RuntimeError("LIBERO and LIBERO-PRO require separate worker processes")
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
