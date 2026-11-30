# Pickup Near a Moved Barrier

- Verify opening prerequisites and use current geometry to assess approach, extraction, and lift clearance. Unknown opening status or missing geometry does not establish clearance.
- Prefer direct or short-offset approaches at the lowest collision-free transit height. Minimize wrist rotation and avoid unnecessary high hovering or long descents.
- If an overhang blocks vertical lifting, extract horizontally toward the measured open side while maintaining grasp height, wrist orientation, and closed jaws. Ensure the entire tool and payload clear the obstruction, not just the TCP.
- Encode horizontal extraction and vertical lift as separate Cartesian stages with distinct `end_pose_index` values and an `after` dependency. Verify grasp and upward clearance before lifting; reacquire failed grasps rather than transporting empty jaws.
- After extraction, preserve measured TCP XY and orientation, using `axes=[z]` for vertical lifting. Use `pickup_lift_guard` feedback to revise blocked paths rather than repeat them.
- For over-drawer transfers, use the measured minimum TCP crossing height and allow for endpoint tolerance before moving horizontally.
- Plan through final placement and release. Once obstacles are cleared, minimize carry height, align the entire payload and fingers over the landing region, and descend directly without unnecessary hovering.
