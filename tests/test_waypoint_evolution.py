"""End-to-end induction, paired scoring and rollback without a simulator or paid requests."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_waypoint_experience import episode, failed

from jev_robot.app import StartRequest, create_app, start_waypoint
from jev_robot.experience_store import for_run, sync
from jev_robot.waypoint_evolution import BATCH_SIZE, TRIAL_WINDOW, evaluate, overview, update_library


def archive(root, number, *, task=None, seed=7, policy=None, result="success", calls=10,
            exposure="changed_experience_signal", model="planner"):
    run = f"run-{number:03d}"
    path = root / "robolab" / "tasks" / "day" / "runs" / run
    (path / "jev").mkdir(parents=True, exist_ok=True)
    request = {"provider": "gpt", "status": "succeeded", "loaded_skills": [{"id": "placing"}],
               "metrics": {exposure: "motion_stall"} if policy and exposure else {}}
    summary, report = episode(failed(), {"status": "completed", "requests": [request],
        "snapshot": {"plan": {"subtasks": [{"mode": "translate"}]}}})
    summary.update(id=run, task_id=task or f"source-{number % 2}", seed=seed, finished_at=run)
    report.update(calls=calls - 1, gpt={"calls": 1, "model": model}, instruction="private scene instruction")
    if policy:
        report["evolution"] = policy
    if result in {"failure", "false_completion"}:
        summary.update(status="failed", result={"task_success": False})
        report["independent_task_success"] = False
        if result == "failure":
            report.update(status="stopped", error="Waypoint decision budget exhausted")
    if result == "cancelled":
        summary.update(status="cancelled", result={"task_success": None})
        report.update(status="cancelled", independent_task_success=None)
    (path / "summary.json").write_text(json.dumps(summary))
    (path / "jev/report.json").write_text(json.dumps(report))
    return path


def seed_library(root):
    for i in range(BATCH_SIZE):
        archive(root, i)
    return sync(root, "robolab")


def select(root, name, seed=7, mode="auto", budget=20):
    request = StartRequest(task_id=name, seed=seed, experience_mode=mode)
    return for_run(root, {"dataset": "robolab"}, request, {"max_calls": budget}, SimpleNamespace(model="planner"))


def test_periodic_induction_deduplicates_scenes_and_pins_trial(tmp_path):
    for i in range(BATCH_SIZE - 1):
        archive(tmp_path, i)
    preview, _ = sync(tmp_path, "robolab", action="preview")
    assert preview["pending"] and not (tmp_path / "waypoint-experience").exists()
    partial, _ = sync(tmp_path, "robolab")
    assert not partial["pending"]
    archive(tmp_path / "cli-2026", BATCH_SIZE - 1)
    library, rows = sync(tmp_path, "robolab")
    assert len(rows) == BATCH_SIZE
    assert overview(library, rows)["scenes"] == 2
    assert library["pending"]["policy"]["rules"] == [
        {"scope": "placing", "signal": "motion_stall", "strategy": "reposition"}]
    assert "private scene" not in json.dumps([library, rows])
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert all(results == (library, rows) for results in pool.map(lambda _: sync(tmp_path, "robolab"), range(5)))
    assert "trial" not in select(tmp_path, "source-1", seed=19)
    assert "trial" not in select(tmp_path, "heldout", mode="frozen")
    assert select(tmp_path, "heldout", mode="shadow")["mode"] == "shadow"
    assert select(tmp_path, "heldout", mode="off")["mode"] == "off"
    assert select(tmp_path, "heldout")["trial"] == library["pending"]["trial"]


def test_unresolved_repetitions_do_not_teach_an_action(tmp_path):
    for i in range(8):
        archive(tmp_path, i, task="same", result="cancelled")
    assert sync(tmp_path, "robolab")[0]["pending"] is None
    archive(tmp_path, 9, task="other", result="failure")
    library, rows = sync(tmp_path, "robolab", action="refresh")
    assert library["pending"]["origin"] == "repeated_failures"
    assert library["pending"]["policy"]["rules"][0]["strategy"] is None
    assert overview(library, rows)["outcomes"] == {"unscored": 8, "failure": 1}


def test_off_frozen_resumes_and_corrupt_reports_do_not_enter_training(tmp_path):
    for i, mode in enumerate(["off", "frozen"]):
        archive(tmp_path, i, policy={"selection": mode})
    resumed = archive(tmp_path, 2) / "summary.json"
    resumed.write_text(json.dumps({**json.loads(resumed.read_bytes()), "resumed_from": "earlier"}))
    bad = archive(tmp_path, 3) / "jev/report.json"
    original = bad.read_bytes()
    bad.write_text("invalid")
    assert not sync(tmp_path, "robolab")[1]
    bad.write_bytes(original)
    assert len(sync(tmp_path, "robolab")[1]) == 1
    bad.unlink()
    assert not sync(tmp_path, "robolab")[1]


def pairs(root, *, exposure="changed_experience_signal", candidate_calls=10, false_completion=False):
    library, _ = seed_library(root)
    active = library["active"]
    for i in range(3):
        task = f"eval-{i}"
        versions = []
        for j in range(2):
            policy = select(root, task)
            versions.append(policy["version"])
            changed = policy["version"] != active["version"]
            if changed:
                assert policy["control_rules"] == active["rules"] and policy["signal"] == "motion_stall"
            result = ("false_completion" if false_completion and i == 2 else "success") if changed else "failure"
            archive(root, 10 + 2 * i + j, task=task, policy=policy, result=result,
                    calls=candidate_calls if changed else 10, exposure=exposure if changed else None)
        assert len(set(versions)) == 2
    return sync(root, "robolab")


def test_paired_promotion_then_separate_architecture_trial_and_rollback(tmp_path):
    library, rows = pairs(tmp_path, candidate_calls=11)
    first = library["history"][0]
    assert first["action"] == "promote"
    assert first["experiment"]["results"]["net_wins"] == 3
    assert library["active"]["version"] == first["version"]
    assert select(tmp_path, "new", mode="frozen")["version"] == first["version"]
    update_library(library, rows, force=True)
    assert library["pending"]["change"] == "module"
    assert library["pending"]["policy"]["modules"] == {"recovery_review": ["motion_stall"]}
    assert library["pending"]["policy"]["rules"] == library["active"]["rules"]
    reverted, _ = sync(tmp_path, "robolab", action="rollback")
    assert reverted["active"] == first["prior"] and not reverted["pending"]
    assert not sync(tmp_path, "robolab", action="refresh")[0]["pending"]
    with pytest.raises(ValueError, match="No promoted"):
        sync(tmp_path, "robolab", action="rollback")


@pytest.mark.parametrize("kwargs", [{"candidate_calls": 12}, {"false_completion": True}])
def test_cost_or_false_completion_vetoes_success_gain(tmp_path, kwargs):
    library, _ = pairs(tmp_path, **kwargs)
    assert library["history"][0]["action"] == "reject"
    assert not library["active"]["rules"]


def test_no_credit_for_unexposed_unmatched_or_duplicate_tasks(tmp_path):
    library, rows = pairs(tmp_path, exposure=None)
    assert not library["history"]
    assert evaluate(library, rows)["pairs"] == 3
    assert evaluate(library, rows)["exposed_pairs"] == 0
    eval_rows = [row for row in rows if row["trial"]]
    for k, key in enumerate(("model", "profile", "scene")):
        eval_rows[k * 2][key] = "mismatch"
    assert evaluate(library, rows)["pairs"] == 0
    first = eval_rows[0]
    assert evaluate(library, [first, {**eval_rows[1], "model": first["model"]}] * 8)["pairs"] == 1


def test_bad_ledger_degrades_to_static_guidance(tmp_path):
    seed_library(tmp_path)
    (tmp_path / "waypoint-experience/robolab/episodes.json").write_text("corrupt")
    assert select(tmp_path, "new")["error"] == "experience_unavailable"


def test_workbench_passes_snapshot_to_worker_and_reuses_it_on_resume(tmp_path, monkeypatch):
    seed_library(tmp_path)
    app = create_app(tmp_path)
    runs = app.state.run_service
    monkeypatch.setattr("jev_robot.app.require_sensor_adapter", lambda: None)
    monkeypatch.setattr("jev_robot.app.planner_config", lambda **_: SimpleNamespace(supports_images=True))
    monkeypatch.setattr("jev_robot.app.api_key", lambda: "local")
    monkeypatch.setattr(runs, "_run_dir", lambda identifier: tmp_path / identifier)
    programs = []

    def start(*args, **kwargs):
        programs.append(kwargs["program"].source)
        return {"id": str(len(programs))}

    monkeypatch.setattr(runs, "start", start)
    with TestClient(app) as client:
        status = client.get("/api/experience/robolab").json()
        assert status["episodes"] == BATCH_SIZE and status["pending"]
        assert client.get("/api/experience/bogus").status_code == 404
        task = "robolab_ReorientAllMugsTask"
        request = StartRequest(task_id=task, consent=True)
        start_waypoint(runs, request)
        frozen = json.loads((tmp_path / "1/jev/execution.json").read_bytes())["evolution"]
        assert frozen["trial"] in programs[-1]
        start_waypoint(runs, request.model_copy(update={"experience_mode": "off"}), resume_from="1")
        assert json.loads((tmp_path / "2/jev/execution.json").read_bytes())["evolution"] == frozen
        for changes in ({"preview": True}, {"use_simulator_truth": True}, {"control_mode": "vlm-direct"}):
            start_waypoint(runs, request.model_copy(update=changes))
            assert "'evolution'" not in programs[-1]


def test_all_candidate_false_completions_veto_even_without_matched_control(tmp_path):
    library, rows = pairs(tmp_path, exposure=None)
    pending = library["pending"]
    repeated = next(r for r in rows if r["version"] == pending["policy"]["version"])
    for row in rows:
        row["changed_exposures"] = ["motion_stall"]
    assert evaluate(library, rows)["decision"] == "promote"
    rows.append({**repeated, "scene": "unmatched", "false_completion": True, "outcome": "failure"})
    assert evaluate(library, rows)["decision"] == "reject"


def test_unrelated_runs_do_not_block_other_experiments_forever(tmp_path):
    library, rows = seed_library(tmp_path)
    policy = select(tmp_path, "source-0")
    assert "trial" not in policy and policy["window"] == library["pending"]["trial"]
    rows.extend({**rows[0], "id": f"other-{i}", "window": policy["window"]} for i in range(TRIAL_WINDOW))
    update_library(library, rows)
    assert not library["pending"] and library["history"][-1]["action"] == "inconclusive"
    assert not library["active"]["rules"]


def test_architecture_needs_actual_reviewer_output_not_just_a_loaded_reminder(tmp_path):
    library, rows = pairs(tmp_path)
    update_library(library, rows, force=True)
    pending = library["pending"]
    for i in range(3):
        row = dict(rows[0], task=f"new-{i}", scene=f"fresh-{i}", trial=pending["trial"])
        rows.append({**row, "id": f"control-{i}", "version": library["active"]["version"], "outcome": "failure"})
        rows.append({**row, "id": f"test-{i}", "version": pending["policy"]["version"],
                     "changed_exposures": ["motion_stall"]})
    assert evaluate(library, rows)["exposed_pairs"] == 0
    for row in rows[-6::2]:
        row["review_exposures"] = ["motion_stall"]
    assert evaluate(library, rows)["exposed_pairs"] == 0
    for row in rows[-5::2]:
        row["review_exposures"] = ["motion_stall"]
    update_library(library, rows)
    assert library["active"]["modules"] == {"recovery_review": ["motion_stall"]}


def test_late_false_completion_from_parallel_trial_reverts_candidate(tmp_path):
    library, rows = pairs(tmp_path)
    approved = library["active"]["version"]
    late = next(row for row in rows if row["version"] == approved)
    rows.append({**late, "id": "late", "outcome": "failure", "false_completion": True})
    update_library(library, rows)
    assert library["history"][-1] == {"action": "rollback", "version": approved}
    assert not library["active"]["rules"]


def test_server_experience_default_can_be_overridden(tmp_path, monkeypatch):
    app = create_app(tmp_path, experience_mode="shadow")
    monkeypatch.setattr("jev_robot.app.start_waypoint", lambda runs, request, **options: request.experience_mode)
    with TestClient(app) as client:
        payload = {"task_id": "robolab_ReorientAllMugsTask", "consent": True}
        assert client.post("/api/runs", json=payload).json() == "shadow"
        assert client.post("/api/runs", json={**payload, "experience_mode": "off"}).json() == "off"
