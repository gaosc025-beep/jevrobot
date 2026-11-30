# Closing Hinged Parts

- Prefer direct pushing from the exterior at a rigid contact point away from the hinge, avoiding handles and fragile surfaces. Maintain the end-effector orientation unless adjustment is necessary. Use grasping only when pushing is infeasible or explicitly required.
- Determine the hinge location, closing direction, and contact point using visual observations and 3D geometry in the world frame. Account for the tool envelope offset relative to the TCP rather than placing the TCP directly on the contact surface.
- After placement, close directly; do not reposition an item preemptively for a possibly protruding handle.
- Plan the complete approach path, lifting over obstacles when necessary. If stalling occurs without part movement, adjust the contact point, approach height, or orientation rather than repeating the same motion.
- Push tangent to the closing arc, updating contact point and direction as the part moves. If it stalls, reassess rather than forcing it or reopening it.
- Eliminate the remaining gap and verify that the free edge is flush with the housing, rather than relying on TCP position, gripper state, or part angle. Retract the gripper if it obstructs visual verification.
