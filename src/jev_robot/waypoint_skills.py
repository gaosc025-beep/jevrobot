"""Load task-specific Markdown guidance for sensor-backed waypoint planning."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from jev_robot.waypoint_prompts import COMPACT_POSE_RULES, PLANNER_SYSTEM, REPLANNER_SYSTEM
from jev_robot.waypoint_schema import ARM_SELECTION
from jev_robot.waypoint_sensor_mug import mug_goals
from jev_robot.waypoint_sensor_prompts import SENSOR_PLANNER_SYSTEM, SENSOR_REPLANNER_SYSTEM
from jev_robot.waypoint_task import container_placement_relations

_SKILL_DIRECTORY = Path(__file__).with_name("skills")
_TOOL_TURN_TARGET = r"(?:(?:the|your)\s+)?(?:gripper|tcp|wrist|end[ -]effector)\b"
_TURNING_TASK = re.compile(
    r"\b(?:rotat(?:e[sd]?|ing|ion)|twist(?:s|ed|ing)?|pivot(?:s|ed|ing)?|flip(?:s|ped|ping)?|tilt(?:s|ed|ing)?|invert(?:s|ed|ing)?)\b"
    rf"(?!\s+{_TOOL_TURN_TARGET})"
    rf"|\bturn(?:s|ed|ing)?\b(?!\s+(?:(?:on|off)\b|{_TOOL_TURN_TARGET}))"
    r"(?:\s+(?:[\w-]+\s+){0,4}(?:knob|dial|valve|lever|switch)\b(?!\s+(?:on|off)\b)"
    r"|[^,.;]{0,48}\b(?:(?:counter|anti)?clockwise|upside down)\b)"
    r"|\b(?:upright|upside[ -]down)\b"
    r"|(?:旋转|转动|翻转|倒置|倾斜|扶正|正立)(?!\s*(?:夹爪|手腕|末端|TCP))|拧",
    re.IGNORECASE,
)
_CONTROL_EFFECT = re.compile(
    r"\b(?:turn|switch|power)\b[^,.;]{0,72}\b(?:on|off)\b"
    r"|\b(?:open|close)\b[^,.;]{0,48}\b(?:knob|dial|valve)\b"
    r"|\b(?:is|are)\s+(?:on|off)(?=\s*(?:[.,;]|$))"
    r"|\b(?:set|adjust|adjusted|aligned|points? to)\b|打开|关闭|开启|调[到至节]|拨动", re.I)
_ROTARY_CONTROL = re.compile(r"\b(?:knob|dial|valve|rotary|pivoting lever)\b|旋钮|转盘|阀门", re.I)
_DRAWER = re.compile(r"\bdrawers?\b|抽屉", re.I)
_SLIDING_PART = re.compile(
    rf"{_DRAWER.pattern}|\bsliding[ -](?:door|panel|lid|cover)s?\b|滑门|推拉门|滑盖", re.I)
_HINGED_PART = re.compile(
    r"\b(?:(?:hinged|swing(?:ing)?)[ -](?:door|lid|panel|cover)|(?:door|lid))s?\b"
    r"|铰链[门盖]|(?:炉|柜|烤箱|冰箱)门|翻盖", re.I)
_OPENING = re.compile(r"\bopen(?:s|ed|ing)?\b|打开|开启|推开|拉开", re.I)
_CLOSURE_SUBPART = re.compile(r"\b(?:handle|hinge|latch|knob)s?\b|把手|门轴|门闩", re.I)
_CLOSURE_OUTCOME = re.compile(
    r"\b(?:(?:fully|completely)\s+)?(?:close[sd]?|closing|shut)\b"
    r"(?!\s+(?:to|around|on|onto)\b)"
    r"|\b(?:seated against|flush with) (?:the )?(?:cabinet |door )?(?:housing|frame)\b"
    r"|关(?:闭|上|严|好)|合上", re.I)
_NEGATED_CUE = re.compile(
    r"(?:\b(?:without|not|never|no)(?:\s+any)?\s+|(?:不要|别|不许|不能|避免|不)\s*)$",
    re.I,
)
_PLATE_PUSHING = re.compile(
    r"\b(?:push(?:es|ed|ing)?|slid(?:es?|ing)?|mov(?:e[sd]?|ing)|place|put|carry)\s+"
    r"(?:(?!(?:and|or|then|to|into|on|onto|off|in|of|from|with|towards?|beside|near|next|"
    r"behind|under|over|against|away|past|by|around|across|along|through|above|below)\b)[\w-]+\s+){0,4}"
    r"plates?\b(?!\s+(?:holders?|racks?|stands?)\b)"
    r"|(?:推(?:动)?|滑动|移动|搬动)\s*(?:盘子|餐盘|碟子)"
    r"|(?:把|将)\s*(?:盘子|餐盘|碟子)\s*(?:推|滑动|移动|搬|放)",
    re.I,
)


def plate_carry_instruction(instruction):
    return _matches(_PLATE_PUSHING, instruction) and not re.search(
        r"\b(?:without (?:lifting|picking)|(?:do not|don't|never) (?:lift|pick up)|"
        r"(?:must|only) (?:push|slide)|(?:push|slide) only)\b|只能推|只许推|(?:不要|不能|禁止)(?:抬起|夹起|拿起)",
        instruction, re.I)


def _visual_goals(node):
    if isinstance(node, dict):
        if isinstance(node.get("criterion"), str):
            yield node
        for child in node.get("children", []):
            yield from _visual_goals(child)


def _matches(cue, *texts):
    return any(not _NEGATED_CUE.search(text[:match.start()])
               for text in texts if isinstance(text, str) for match in cue.finditer(text))


def supports_turning(spec):
    instruction = spec.get("instruction", "")
    instruction = instruction if isinstance(instruction, str) else ""
    if _matches(_TURNING_TASK, instruction):
        return True
    # A paraphrase cannot override the specified operation.
    if _TURNING_TASK.search(instruction):
        return False
    goals = tuple(_visual_goals(spec.get("goal_tree")))
    if _matches(_TURNING_TASK, *(goal["criterion"] for goal in goals)):
        return True
    entities = spec.get("entities", {})
    single_goal_instruction = instruction if len(goals) == 1 else ""
    # For indirect language, corroborate the requested effect with a goal-linked measurement.
    for goal in goals:
        linked = [entities[name].get("mechanics", {})
                  for name in goal.get("entity_ids", []) if name in entities]
        if (_matches(_CONTROL_EFFECT, goal["criterion"], single_goal_instruction)
                and any(_matches(_ROTARY_CONTROL, item.get("semantic_segmentation_label")) for item in linked)):
            return True
    return False


def needs_rotation_comparison(spec):
    if supports_turning(spec):
        return True
    for goal in _visual_goals(spec.get("goal_tree")):
        if not _matches(_OPENING, goal["criterion"]) and not _matches(_CLOSURE_OUTCOME, goal["criterion"]):
            continue
        for name in goal.get("entity_ids", []):
            label = spec["entities"][name].get("mechanics", {}).get("semantic_segmentation_label")
            if _matches(_HINGED_PART, label) and not _matches(_SLIDING_PART, label, goal["criterion"]):
                return True
    return False


def _supports_sliding_closure(goal, entities, *, part_pattern=_SLIDING_PART):
    if (goal.get("placement_relation", "none") != "none"
            or not _matches(_CLOSURE_OUTCOME, goal.get("criterion"))):
        return False
    return any(mechanics.get("measurement_role") == "body"
               and _matches(part_pattern, mechanics.get("semantic_segmentation_label"))
               for name in goal.get("entity_ids", [])
               if (mechanics := entities.get(name, {}).get("mechanics")))


def hinged_closure_target(goal, entities):
    """Use a uniquely registered moving door/lid and its fixed parent."""
    if (goal.get("placement_relation", "none") != "none"
            or not _matches(_CLOSURE_OUTCOME, goal.get("criterion"))
            or _supports_sliding_closure(goal, entities)):
        return None
    targets = []
    for name in goal.get("entity_ids", []):
        entity = entities.get(name, {})
        parent = entity.get("parent_id")
        mechanics = entity.get("mechanics", {})
        label = mechanics.get("semantic_segmentation_label")
        if (entity.get("interactive") and entity.get("kind") == "link"
                and entities.get(parent, {}).get("kind") in {"rigid_body", "link"}
                and mechanics.get("measurement_role") in {"body", "interaction_feature"}
                and _matches(_HINGED_PART, label) and not _matches(_SLIDING_PART, label, goal.get("criterion"))
                and not _matches(_CLOSURE_SUBPART, label)):
            targets.append((name, parent))
    return targets[0] if len(targets) == 1 else None


def closure_goals(task_spec):
    entities = task_spec["entities"]
    return {goal["id"]: goal for goal in task_spec["goal_tree"].get("children", [])
            if _supports_sliding_closure(goal, entities) or hinged_closure_target(goal, entities)}


def sliding_closure_goals(task_spec, *, drawers_only=False):
    return {goal["id"]: goal for goal in task_spec["goal_tree"].get("children", [])
            if _supports_sliding_closure(goal, task_spec["entities"],
                                         part_pattern=_DRAWER if drawers_only else _SLIDING_PART)}


def obstructed_pickup_targets(goal, entities, *, drawer_only=False):
    """Return the goal-linked payload and articulated barrier candidates."""
    if goal.get("placement_relation") != "inside":
        return ()
    linked = {name: entities[name] for name in goal.get("entity_ids", []) if name in entities}
    candidates = set(linked)
    candidates.update(part["parent_id"] for part in linked.values()
                      if part.get("mechanics", {}).get("measurement_role") == "target_region"
                      and part.get("parent_id") in entities)
    pairs = []
    moving_parts = (_DRAWER,) if drawer_only else (_SLIDING_PART, _HINGED_PART)
    for name in sorted(candidates):
        part = entities[name]
        label = part.get("mechanics", {}).get("semantic_segmentation_label")
        if (not part.get("interactive")
                or not any(_matches(pattern, label) for pattern in moving_parts)
                or _matches(_CLOSURE_SUBPART, label)):
            continue
        # Sensor registration derives kind from the entity's own parent. An
        # unparented drawer front may be a rigid_body with its own visible pull.
        if part.get("kind") != "link" and not (
            part.get("kind") == "rigid_body"
            and part.get("mechanics", {}).get("measurement_role") == "body"
            and any(child.get("parent_id") == name
                    and child.get("interactive")
                    and (mechanics := child.get("mechanics", {})).get("measurement_role") == "interaction_feature"
                    and _matches(_CLOSURE_SUBPART, mechanics.get("semantic_segmentation_label"),
                                 mechanics.get("interaction_feature")) for child in entities.values())
        ):
            continue
        pairs.extend((payload, name) for payload, entity in linked.items()
                     if payload not in {name, part.get("parent_id")} and entity.get("interactive")
                     and entity.get("kind") == "rigid_body"
                     and entity.get("mechanics", {}).get("measurement_role") == "body")
    return tuple(pairs)


def _goal_skill_ids(state, *, plate_pushing):
    spec = state.get("task_spec", {})
    goals = {goal.get("id"): goal for goal in spec.get("goal_tree", {}).get("children", [])}
    observation = state.get("observation") or {}
    facts = observation.get("facts", {})
    values, common = facts.get("values", facts), facts.get("common_metadata", {})

    def observed(reference):
        item = values.get(reference, {})
        return (item.get("value") is True and item.get("availability", common.get("availability")) == "known"
                and all(item.get(key, common.get(key)) == observation.get(key)
                        for key in ("episode_id", "physics_step")))

    def ready(goal):
        return all(observed(goals.get(parent, {}).get("fact_ref")) for parent in goal.get("after", []))

    ready_goals = [goal for goal in goals.values() if ready(goal)]
    pending = {goal.get("id"): goal for goal in ready_goals if not observed(goal.get("fact_ref"))}
    identifiers = []
    if any(relation.goal_id in pending for relation in container_placement_relations(spec)):
        identifiers.append("placing")
    relative = [goal for goal in ready_goals if goal.get("placement_relation") == "relative"]
    if relative and not plate_pushing:
        # A visual directional judgment can pass even when the official evaluator still fails.
        disagree = ((observation.get("evaluation") or {}).get("task_success") is False
                    and all(observed(goal.get("fact_ref")) for goal in goals.values()
                            if goal.get("temporal", "current") == "current"))
        if any(goal.get("id") in pending or (disagree and goal.get("temporal", "current") == "current")
               for goal in relative):
            identifiers.append("relative_placing")
    entities = spec.get("entities", {})
    if (spec.get("tool", {}).get("geometry", {}).get("source") == "robolab_panda_gripper_open_target"
            and any(goal["id"] in pending for goal in mug_goals(spec).values())):
        identifiers.append("mug_reorientation")
    # Pickup clearance is relevant as soon as this route is contemplated. A
    # false/unknown opening verdict is not evidence that the barrier is absent.
    if any(obstructed_pickup_targets(goal, entities) and not observed(goal.get("fact_ref"))
           for goal in goals.values()):
        identifiers.append("obstructed_pickup")
    if any(_supports_sliding_closure(goal, entities) for goal in pending.values()):
        identifiers.append("sliding_closure")
    if any(hinged_closure_target(goal, entities) for goal in pending.values()):
        identifiers.append("hinged_closure")
    return tuple(identifiers)


def load_applicable_skills(state, *, sensor_mode):
    """Select guidance from the task and the measured state."""
    spec = state.get("task_spec")
    if not sensor_mode or not isinstance(spec, dict):
        return []
    identifiers = ["turning"] if supports_turning(spec) else []
    if ARM_SELECTION in spec.get("capabilities", ()):
        identifiers.insert(0, "bimanual")
    plate_pushing = plate_carry_instruction(spec.get("instruction"))
    if plate_pushing:
        identifiers.append("plate_pushing")
    identifiers.extend(_goal_skill_ids(state, plate_pushing=plate_pushing))
    selected = []
    for skill_id in identifiers:
        path = _SKILL_DIRECTORY / f"{skill_id}.md"
        content = path.read_text(encoding="utf-8").strip()
        selected.append({
            "id": skill_id,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "content": content,
        })
    return selected


def build_system_prompt(*, sensor_mode, skills=(), replan=False, compact_output=True):
    base = SENSOR_PLANNER_SYSTEM if sensor_mode else PLANNER_SYSTEM
    if not sensor_mode:
        skills = ()
    if skills:
        sections = [
            "Applicable task-specific planning knowledge follows. Use it only with current evidence. "
            "TaskSpec, planner contract, schema and safety take precedence. Skills add no goals, "
            "capabilities or acceptance conditions."
        ]
        sections.extend(skill["content"] for skill in skills)
        base += "\n\n" + "\n\n".join(sections)
    if replan:
        base += "\n" + (SENSOR_REPLANNER_SYSTEM if sensor_mode else REPLANNER_SYSTEM)
    if compact_output:
        base += "\n" + COMPACT_POSE_RULES
    return base, [{"id": skill["id"], "sha256": skill["sha256"]} for skill in skills]
