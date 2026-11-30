# Plate Relocation via Grasping Instead of Pushing

- When `planning_guidance.plate_carry` is present, only the registered plate may be moved. Leave neighboring objects in place, including during recovery. Never push, drag, or nudge the plate.
- Use one ordered world path. At clearance height orient the hand and hover over an exposed rim, open the jaws, descend to straddle the edge, then issue a real `gripper_target=close` at the rim. A top-down edge pinch is possible without seeing the underside. Choose the side and wrist angle from current plate samples, calibrated jaw axis and nearby obstacles, not a fixed side or recorded coordinates.
- Make the first post-close pose a vertical lift at the same XY. The plate itself must rise before lateral transport. Carry over measured obstacles, lower at the requested relation to the reference, then open. Declare only the plate's displacement as an object effect. Keep `end_pose_index` and `after` consistent with these jaw handoffs.
- Missing clearance evidence calls for inspecting a different edge or requesting a fresh observation. If no grounded carry is available, report blocked. Do not clear the route by relocating a distractor.
