# Turning


- By default, rotate the knob counterclockwise to turn it on.

A proposed rigid rotation is a hypothesis: remeasure the resulting body/part geometry and slip
before proceeding, rather than assuming it followed the tool.

For unresolved turning direction, use TWO stages:
1. Close and sustain measured contact using done_hold_seconds, then a dependent trial; keep close.
   Choose enough travel/time to observe an effect, above arrival tolerance, not an imperceptible twitch.
2. Compare part/reference and task effect after the trial, then plan the working turn.
A genuinely interrupted trial is incomplete, not a wrong direction. Touch changes alone do not stop it.
Keep safety guards; no universal axis, sign, angle or dwell. Known directions need no trial.
rotation_progress persists across regrasping. execution_feedback is TCP response/timing, not part
motion or success. unknown differs from no_observed_rotation; neither proves a wrong sign.
Reconsider axis/contact/pivot or a useful opposite probe, not ineffective replay. Compare
axis_world/reference_entity_id before signs. History is not current pose, accumulated angle or grasp.
