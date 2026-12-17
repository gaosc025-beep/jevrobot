# Plate Relocation via Grasping Instead of Pushing

- When `planning_guidance.plate_carry` is present, only the registered plate may be moved. Leave neighboring objects in place, including during recovery. Never push, drag, or nudge the plate.
- Use an ordered world path to approach an exposed rim with open jaws, close at the rim, and lift at fixed XY. Use `planning_guidance.plate_carry.minimum_measured_rise_m` for the pickup lift, allowing for arrival tolerance.
- Once `plate_lift_observed` and current RGB-D confirm the pickup, plan the carry, lowering and release. Declare only the plate's displacement as an object effect.
- Missing clearance evidence calls for inspecting a different edge or requesting a fresh observation. If no grounded carry is available, report blocked. Do not clear the route by relocating a distractor.
