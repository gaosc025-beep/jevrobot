"""Local waypoint experience ledger. No network, model calls, robot control or source edits."""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
from pathlib import Path

from cap_policy.runtime.runtime_support import _write_json
from jev_robot.runtime import DEFAULT_DATA_DIR
from jev_robot.waypoint_autorepair import diagnose_repairs
from jev_robot.waypoint_evolution import (
    digest, engine_version, new_library, overview, rollback, snapshot, update_library,
)
from jev_robot.waypoint_experience import extract_episode

DATASETS = ("robolab", "libero", "robodojo")
LOG = logging.getLogger(__name__)


def _read(path):
    return json.loads(path.read_bytes())


def _extract(path, summary):
    report = _read(path)
    if not (data := extract_episode(summary, report)):
        return None
    assignment = report.get("evolution") or {}
    if assignment.get("selection") in {"off", "frozen"}:
        return None
    task = summary["task_id"]
    costs = [report.get("calls"), (report.get("gpt") or {}).get("calls")]
    if not isinstance(task, str) or type(summary["seed"]) is not int:
        return None
    # Reconstruct from the actual execution every time the archive changes.
    # A proposed repair in the worker snapshot is not evidence of recurrence.
    data["repairs"] = diagnose_repairs(report.get("waypoint_records") or (), history=report.get("history") or ())
    return {**data, "id": summary["id"], "task": task, "finished": str(summary.get("finished_at") or ""),
            "scene": digest([task, summary["seed"], summary.get("init_state_id")]),
            "profile": assignment.get("profile"), "trial": assignment.get("trial"),
            "version": assignment.get("version"), "window": assignment.get("window"),
            "model": digest([report.get("question_version"), report.get("instruction"),
                             (report.get("gpt") or {}).get("model"), report.get("jev_model"),
                             report.get("decision_model"), report.get("motion_executor")]),
            "calls": sum(costs) if all(type(n) is int and n >= 0 for n in costs) else None}


def _scan(root, dataset, cache):
    # Both the workbench and default CLI output keep a dataset subdirectory.
    # Re-read a multi-MB report only if its own or the summary's fingerprint changes.
    current = {}
    extractor = digest([Path(__file__).with_name(name).read_text() for name in
                        ("experience_store.py", "waypoint_experience.py", "waypoint_autorepair.py")])
    for folder in (root / dataset, *root.glob(f"cli-*/{dataset}")):
        for pattern in ("tasks/*/runs/run-*/summary.json", "run-*/summary.json"):
            for path in folder.glob(pattern):
                report = path.parent / "jev" / "report.json"
                try:
                    stamp = [extractor] + [[s.st_mtime_ns, s.st_size, s.st_ino] for s in (path.stat(), report.stat())]
                    identifier = path.parent.name
                    prior = cache.get(identifier, {})
                    if prior.get("stamp") == stamp:
                        current[identifier] = prior
                        continue
                    summary = _read(path)
                    if summary.get("id") != identifier or summary.get("resumed_from"):
                        continue
                    if summary.get("status") not in {"failed", "succeeded", "cancelled", "infra_failed"}:
                        continue
                    current[identifier] = {"stamp": stamp, "episode": _extract(report, summary)}
                except FileNotFoundError:
                    continue
                except (OSError, KeyError, AttributeError, TypeError, ValueError) as error:
                    LOG.warning("Skipping unreadable waypoint archive %s (%s)", path, type(error).__name__)
    return current


def _episodes(cache):
    return sorted((c["episode"] for c in cache.values() if c.get("episode")),
                  key=lambda row: (row["finished"], row["id"]))


def _paths(root, dataset):
    if dataset not in DATASETS:
        raise ValueError("Unsupported experience dataset")
    folder = Path(root) / "waypoint-experience" / dataset
    return folder / "episodes.json", folder / (engine_version() + ".json")


def _library(path):
    return _read(path) if path.is_file() else new_library(path.stem)


def sync(root, dataset, *, action="auto"):
    """Serialize writers across CLI and workbench launches. Preview is completely read-only."""
    ledger, version = _paths(root, dataset)
    if action in {"status", "preview"}:
        library = _library(version)
        cache = _read(ledger) if ledger.is_file() else {}
        if action == "preview":
            rows = _episodes(_scan(Path(root), dataset, cache))
            update_library(library, rows, force=True)
            return library, rows
        return library, _episodes(cache)
    if action not in {"auto", "refresh", "rollback"}:
        raise ValueError("Unknown experience operation")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with (ledger.parent / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        library = _library(version)
        cache = _read(ledger) if ledger.is_file() else {}
        if action == "rollback":
            rollback(library)
            rows = _episodes(cache)
        else:
            current = _scan(Path(root), dataset, cache)
            rows = _episodes(current)
            update_library(library, rows, force=action == "refresh")
            if current != cache:
                _write_json(ledger, current, compact=True)
        _write_json(version, library)
    return library, rows


def for_run(root, task, request, options, config):
    """Produce a closed, serializable worker snapshot before the simulator starts."""
    mode = request.experience_mode
    if mode == "off":
        return {"mode": "off", "selection": "off"}
    try:
        library, rows = sync(root, task["dataset"], action="status" if mode == "frozen" else "auto")
        seed = request.seed if request.seed is not None else task["default_seed"]
        initial = request.init_state_id
        if initial is None and "init_state_count" in task:
            initial = task.get("default_init_state_id", 0)
        scene = digest([request.task_id, seed, initial])
        profile = digest([{k: v for k, v in options.items() if k not in {"decision_load_seconds", "experience_mode"}},
                          getattr(config, "model", None), getattr(config, "reasoning_effort", None),
                          os.getenv("TYPESAFE_MODEL", "jev-latest")])
        return snapshot(library, rows, mode=mode, task=request.task_id, scene=scene, profile=profile)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        LOG.exception("Waypoint experience unavailable. Using static guidance for this run.")
        return {"mode": "off", "selection": "off", "error": "experience_unavailable"}


def main():
    parser = argparse.ArgumentParser(description="Inspect and maintain the local waypoint experience library")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dataset", choices=DATASETS, default="robolab")
    parser.add_argument("action", choices=["status", "preview", "refresh", "rollback"], default="status", nargs="?")
    args = parser.parse_args()
    try:
        library, rows = sync(args.data_dir, args.dataset, action=args.action)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(overview(library, rows), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
