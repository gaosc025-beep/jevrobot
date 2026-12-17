"""Induce one bounded intervention at a time and compare frozen policies on held-out tasks."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from jev_robot.waypoint_autorepair import _ACTIONS, _REASONS, _SCOPES
from jev_robot.waypoint_experience import SIGNALS, STATIC_SKILLS

BATCH_SIZE = 5
MIN_PAIRS = 3
MAX_CALL_GROWTH = .10
TRIAL_WINDOW = 30
REVIEW_SIGNALS = {"motion_stall", "motion_axes", "pickup_clearance", "grip_loss"}
STRATEGIES = {"inspect", "regrasp", "release", "turn", "reposition"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()[:20]


def engine_version():
    """Code and static skills are part of the baseline, including the experience renderer."""
    root = Path(__file__).parent
    paths = [*root.glob("waypoint_*.py"), *root.glob("skills/*.md"), root / "embodied_motion.py",
             root / "experience_store.py"]
    return digest([(path.name, hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(paths)])


def new_library(engine):
    baseline = {"version": digest([engine, "baseline"]), "rules": [], "modules": {}}
    return {"engine": engine, "active": baseline, "pending": None, "history": [],
            "reviewed": [], "diagnostics": []}


def _scope(episode):
    skills = set(episode["skills"]) & STATIC_SKILLS
    if "mug_reorientation" in skills:
        skills.discard("turning")
    return next(iter(skills)) if len(skills) == 1 else "*"


def _diagnose(episodes):
    """Deduplicate support by scene. WP frequency is useful for debugging, never extra votes."""
    groups = defaultdict(list)
    for episode in episodes:
        for signal in episode["failures"].keys() & SIGNALS:
            groups[signal, _scope(episode)].append(episode)
    for (signal, scope), rows in groups.items():
        recovered = [r for r in rows if r["recoveries"].get(signal)]
        verified = [r for r in recovered if r["outcome"] == "success"]
        strategies = defaultdict(set)
        for row in verified:
            for strategy in row["strategies"].get(signal, {}).keys() & STRATEGIES:
                strategies[strategy].add(row["task"])
        choices = sorted((len(tasks), name) for name, tasks in strategies.items() if len(tasks) >= 2)
        # A tied or weak association does not justify suggesting an action.
        # Multi-skill tasks and old runs without a skill tag can only teach general checks.
        strategy = (choices[-1][1] if scope != "*" and choices and
                    (len(choices) == 1 or choices[-1][0] > choices[-2][0]) else None)
        yield {"signal": signal, "scope": scope, "strategy": strategy,
               "events": sum(r["failures"][signal] for r in rows),
               "scenes": len({r["scene"] for r in rows}),
               "repeated_scenes": len({r["scene"] for r in rows if r["failures"][signal] >= 2}),
               "recovered_scenes": len({r["scene"] for r in recovered}),
               "verified_tasks": len({r["task"] for r in verified}),
               "source_tasks": sorted({r["task"] for r in rows}),
               "sources": sorted(r["id"] for r in rows)}


def _propose(library, episodes):
    groups = sorted(_diagnose(episodes), key=lambda g: (
        -g["verified_tasks"], -g["recovered_scenes"], -g["scenes"], -g["repeated_scenes"], g["signal"], g["scope"]))
    library["diagnostics"] = groups
    active = library["active"]
    rejected = {event["version"] for event in library["history"] if event["action"] in {"reject", "rollback"}}
    expired = {event["version"]: event["experiment"] for event in library["history"]
               if event["action"] == "inconclusive"}
    for group in groups:
        # Repeated failures can suggest checks. Only verified recoveries can suggest actions.
        if group["verified_tasks"] < 2 and (len(group["source_tasks"]) < 2 or len(group["sources"]) < 3):
            continue
        rule = {key: group[key] for key in ("signal", "scope", "strategy")}
        key = (rule["signal"], rule["scope"])
        previous = next((r for r in active["rules"] if (r["signal"], r["scope"]) == key), None)
        modules = active["modules"]
        if previous == rule:
            # A separate experiment isolates the effect of adding a local review stage.
            enabled = modules.get("recovery_review", [])
            if rule["signal"] not in REVIEW_SIGNALS or rule["signal"] in enabled:
                continue
            modules = {"recovery_review": sorted([*enabled, rule["signal"]])}
        rules = ([rule if r == previous else r for r in active["rules"]] if previous
                 else [*active["rules"], rule])
        version = digest([library["engine"], rules, modules])
        if version in rejected or version == active["version"]:
            continue
        # A fresh task can revive an inconclusive experiment. Never recycle its old pairs.
        if version in expired and not set(group["source_tasks"]) - set(expired[version]["source_tasks"]):
            continue
        return {"policy": {"version": version, "rules": rules, "modules": modules},
                "trial": digest([active["version"], version, group["sources"]]),
                "signal": rule["signal"], "source_tasks": group["source_tasks"],
                "origin": "verified_recoveries" if group["verified_tasks"] >= 2 else "repeated_failures",
                "sources": group["sources"], "change": "module" if previous == rule else "prompt"}


def _arms(library, episodes):
    """Match the same scene, instruction, models, controller and budgets within one trial."""
    pending = library["pending"]
    arms = defaultdict(dict)
    for row in episodes:
        if (row.get("trial") != pending["trial"] or row["task"] in pending["source_tasks"]
                or row["outcome"] not in {"success", "failure"} or row["calls"] is None):
            continue
        for arm, policy in (("control", library["active"]), ("candidate", pending["policy"])):
            if row.get("version") == policy["version"]:
                arms[row["scene"], row["profile"], row["model"]].setdefault(arm, row)
    return arms


def evaluate(library, episodes):
    pending = library["pending"]
    pairs = {}
    for arms in _arms(library, episodes).values():
        if len(arms) != 2:
            continue
        control, candidate = arms["control"], arms["candidate"]
        # Make one vote per independent task, even for a heavily repeated easy scene.
        pairs.setdefault(control["task"], (control, candidate))
    gain = sum(int(b["outcome"] == "success") - int(a["outcome"] == "success") for a, b in pairs.values())
    exposure = "review_exposures" if pending["change"] == "module" else "changed_exposures"
    exposed = [(a, b) for a, b in pairs.values() if pending["signal"] in b[exposure]]
    effective_gain = sum(int(b["outcome"] == "success") - int(a["outcome"] == "success") for a, b in exposed)
    calls = [sum(pair[i]["calls"] for pair in pairs.values()) for i in (0, 1)]
    # An unpaired attempt or duplicate seed can still reveal a false success.
    false_completions = sum(row["false_completion"] for row in episodes
                            if row.get("trial") == pending["trial"]
                            and row.get("version") == pending["policy"]["version"])
    passed = (gain > 0 and effective_gain > 0 and not false_completions and calls[0] > 0
              and calls[1] <= calls[0] * (1 + MAX_CALL_GROWTH))
    ready = false_completions > 0 or (len(pairs) >= MIN_PAIRS and len(exposed) >= 2)
    return {"pairs": len(pairs), "exposed_pairs": len(exposed), "net_wins": gain,
            "calls": calls, "false_completions": false_completions,
            "run_pairs": [[a["id"], b["id"]] for a, b in pairs.values()],
            "decision": ("promote" if passed else "reject") if ready else "collect"}


def update_library(library, episodes, *, force=False):
    """Only completed archives advance the clock. Rechecking the same run is idempotent."""
    # An overlapping worker can report a false completion after the other pairs have finished.
    promoted = {event["experiment"]["trial"] for event in library["history"]
                if event["action"] == "promote" and event["version"] == library["active"]["version"]}
    if promoted and any(e["false_completion"] and e.get("trial") in promoted
                        and e.get("version") == library["active"]["version"] for e in episodes):
        rollback(library)
    if pending := library["pending"]:
        results = evaluate(library, episodes)
        pending["results"] = results
        decision = results["decision"]
        if decision == "collect" and sum(e.get("window") == pending["trial"] for e in episodes) >= TRIAL_WINDOW:
            decision = "inconclusive"
            results["decision"] = decision
        if decision != "collect":
            library["history"].append({"action": decision, "version": pending["policy"]["version"],
                                       "prior": library["active"], "experiment": pending})
            if decision == "promote":
                library["active"] = pending["policy"]
            library["pending"] = None
    ids = {r["id"] for r in episodes}
    if not force and len(ids - set(library["reviewed"])) < BATCH_SIZE:
        return
    library["reviewed"] = sorted(ids)
    proposal = _propose(library, episodes)
    if proposal and not library["pending"]:
        library["pending"] = proposal
        proposal["results"] = evaluate(library, episodes)


def rollback(library):
    for event in reversed(library["history"]):
        if event["action"] == "promote" and event["version"] == library["active"]["version"]:
            library["history"].append({"action": "rollback", "version": event["version"]})
            library["active"] = event["prior"]
            library["pending"] = None
            return
    raise ValueError("No promoted experience version to roll back")


def _repair_codes(row):
    """The worker receives only closed labels. Keep goals, targets and WP evidence in the local ledger."""
    for repair in row.get("repairs") or ():
        if not isinstance(repair, dict):
            continue
        kind, scope, reason = (repair.get(key) for key in ("kind", "scope", "reason"))
        if (all(isinstance(code, str) for code in (kind, scope, reason))
                and kind in _ACTIONS and scope in _SCOPES and reason in _REASONS):
            yield kind, scope, reason


def _unresolved(library, episodes):
    """Replay the chronological ledger, independent of the cross-task induction interval."""
    excluded = {event["version"] for event in library["history"] if event["action"] in {"rollback", "reject"}}
    unresolved = {}
    for row in episodes:
        key = row["task"], row["scene"]
        if row["outcome"] == "success":
            unresolved.pop(key, None)
        elif row.get("version") not in excluded:
            for kind, scope, reason in _repair_codes(row):
                unresolved.setdefault(key, {})[kind, scope] = reason
    return unresolved


def snapshot(library, episodes, *, mode, task, scene, profile):
    """Pin an entire run to one policy. Never initiate extra simulator or model requests."""
    if mode not in {"auto", "shadow", "frozen"}:
        return {"mode": "off", "selection": "off"}
    policy = library["active"]
    assignment = {"mode": "shadow" if mode == "shadow" else "auto",
                  "engine": library["engine"], "profile": profile, "selection": mode}
    if mode == "auto" and (local := _unresolved(library, episodes).get((task, scene))):
        assignment["repairs"] = [{"kind": kind, "scope": scope, "reason": reason}
                                 for (kind, scope), reason in sorted(local.items())]
        # Avoid crediting the candidate for a local intervention absent from its paired baseline.
        profile = assignment["profile"] = digest([profile, assignment["repairs"]])
    pending = library["pending"]
    if mode == "auto" and pending:
        assignment["window"] = pending["trial"]
    if mode == "auto" and pending and task not in pending["source_tasks"]:
        attempts = [seen for (original_scene, original_profile, _), seen in _arms(library, episodes).items()
                    if (original_scene, original_profile) == (scene, profile)]
        seen = attempts[-1] if attempts else {}
        # Alternate which arm goes first across new scenes; fill an unmatched pair first.
        candidate = ("control" in seen if seen else int(scene[-1], 16) % 2 == 1)
        if "candidate" not in seen:
            if candidate:
                policy = pending["policy"]
                if pending["change"] == "prompt":
                    assignment["control_rules"] = library["active"]["rules"]
                    assignment["signal"] = pending["signal"]
            assignment["trial"] = pending["trial"]
        elif "control" not in seen:
            assignment["trial"] = pending["trial"]
    return {**assignment, **{key: policy[key] for key in ("version", "rules", "modules")}}


def overview(library, episodes):
    unresolved = _unresolved(library, episodes)
    return {"engine": library["engine"], "episodes": len(episodes),
            "scenes": len({r["scene"] for r in episodes}), "outcomes": dict(Counter(r["outcome"] for r in episodes)),
            "false_completions": sum(r["false_completion"] for r in episodes),
            "repair_counts": dict(Counter(kind for row in episodes for kind, _, _ in _repair_codes(row))),
            "unresolved_repair_counts": dict(Counter(kind for local in unresolved.values() for kind, _ in local)),
            "scenes_with_repairs": len(unresolved),
            "new_episodes": len({r["id"] for r in episodes} - set(library["reviewed"])),
            "batch_size": BATCH_SIZE, "active": library["active"], "pending": library["pending"],
            "diagnostics": [{k: v for k, v in g.items() if k not in {"source_tasks", "sources"}}
                            for g in library["diagnostics"]],
            "history": [{k: event[k] for k in ("action", "version")} for event in library["history"]]}
