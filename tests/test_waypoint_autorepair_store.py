"""Check the full archive-to-worker repair path, independently of global skill trials."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_waypoint_autorepair import approach, observed, pickup, record, stall
from test_waypoint_evolution import archive, pairs, select

from jev_robot.app import StartRequest
from jev_robot.experience_store import for_run, sync
from jev_robot.waypoint_evolution import overview, snapshot


TASK = "unseen-shelf"
STAGE = {"kind": "stage_regrasp", "scope": "mug_reorientation", "reason": "joint_limit"}
ANGLE = {"kind": "change_approach", "scope": "mug_reorientation", "reason": "ik_rejected"}


def failed_run(root, n=1, *, policy=None):
    path = archive(root, n, task=TASK, result="cancelled", policy=policy) / "jev/report.json"
    report = json.loads(path.read_bytes())
    blocked, entry = stall(), approach()
    report["waypoint_records"] = [pickup(), record(7, angle=1.19), blocked, entry]
    report["history"] = [observed(blocked), observed(entry, gap=.08, accepted=False)]
    path.write_text(json.dumps(report))
    return path


def test_cancelled_single_episode_immediately_repairs_only_the_exact_scene(tmp_path):
    failed_run(tmp_path)
    first = select(tmp_path, TASK)
    assert first["repairs"] == [ANGLE, STAGE]
    assert "wp_0006" not in json.dumps(first) and "vessel" not in json.dumps(first)
    assert "repairs" not in select(tmp_path, TASK, seed=8)
    assert "repairs" not in select(tmp_path, "other")
    request = StartRequest(task_id=TASK, seed=7, init_state_id=3)
    assert "repairs" not in for_run(tmp_path, {"dataset": "robolab"}, request, {}, SimpleNamespace())
    for mode in ("off", "shadow", "frozen"):
        assert "repairs" not in select(tmp_path, TASK, mode=mode)
    library, rows = sync(tmp_path, "robolab", action="status")
    assert not library["pending"] and not library["reviewed"]
    row, = rows
    assert row["outcome"] == "unscored" and row["repairs"][0]["evidence"] == ["wp_0006", "wp_0007", "wp_0009"]
    stats = overview(library, rows)
    assert stats["repair_counts"] == stats["unresolved_repair_counts"] == {"stage_regrasp": 1, "change_approach": 1}
    assert stats["scenes_with_repairs"] == 1


def test_only_a_later_official_success_retires_the_repair_and_new_failure_can_restore_it(tmp_path):
    failed_run(tmp_path)
    archive(tmp_path, 2, task=TASK, result="false_completion")
    archive(tmp_path, 3, task=TASK, seed=8)
    assert select(tmp_path, TASK)["repairs"] == [ANGLE, STAGE]
    archive(tmp_path, 4, task=TASK)
    assert "repairs" not in select(tmp_path, TASK)
    summary = overview(*sync(tmp_path, "robolab", action="status"))
    assert summary["repair_counts"]["stage_regrasp"] == 1 and not summary["unresolved_repair_counts"]
    failed_run(tmp_path, 5)
    assert select(tmp_path, TASK)["repairs"] == [ANGLE, STAGE]


def test_deleted_or_corrected_reports_no_longer_supply_stale_evidence(tmp_path):
    path = failed_run(tmp_path)
    policy = select(tmp_path, TASK)
    # A previous recommendation included in the archived policy is not a new diagnosis.
    archive(tmp_path, 2, task=TASK, policy=policy, result="failure")
    report = json.loads(path.read_bytes())
    report["waypoint_records"].pop()
    path.write_text(json.dumps(report))
    assert select(tmp_path, TASK)["repairs"] == [STAGE]
    path.unlink()
    assert "repairs" not in select(tmp_path, TASK)


@pytest.mark.parametrize("mode", ["off", "frozen", "shadow"])
def test_training_exclusions_also_apply_to_repairs(tmp_path, mode):
    failed_run(tmp_path, policy={"selection": mode})
    assert ("repairs" in select(tmp_path, TASK)) == (mode == "shadow")


def test_untrusted_fields_are_dropped_and_treatment_is_part_of_trial_matching(tmp_path):
    failed_run(tmp_path)
    library, rows = sync(tmp_path, "robolab")
    args = dict(mode="auto", task=TASK, scene=rows[0]["scene"], profile="base")
    rows[0]["repairs"].extend([
        {**STAGE, "target": "junk", "action": "arbitrary"}, {**ANGLE, "scope": "junk"},
        {**STAGE, "kind": ["junk"]}, {**ANGLE, "reason": "arbitrary"}, None])
    snap = snapshot(library, rows, **args)
    assert snap["repairs"] == [ANGLE, STAGE]
    assert snap["profile"] != snapshot(library, [], **args)["profile"]


def test_rolled_back_policy_cannot_reintroduce_its_repairs(tmp_path):
    library, _ = pairs(tmp_path)
    failed_run(tmp_path, 18, policy=library["active"])
    assert select(tmp_path, TASK)["repairs"] == [ANGLE, STAGE]
    sync(tmp_path, "robolab", action="rollback")
    assert "repairs" not in select(tmp_path, TASK)


def test_changing_diagnoser_invalidates_the_cached_episode(tmp_path, monkeypatch):
    failed_run(tmp_path)
    assert select(tmp_path, TASK)["repairs"]
    monkeypatch.setattr("jev_robot.experience_store.diagnose_repairs", lambda *a, **kw: [])
    assert select(tmp_path, TASK)["repairs"]  # Same cache key.
    original = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path: original(path) + (
        "# updated" if path.name == "waypoint_autorepair.py" else ""))
    assert "repairs" not in select(tmp_path, TASK)
