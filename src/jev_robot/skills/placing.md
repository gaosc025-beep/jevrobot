# Placing Into a Receptacle

- Plan each continuous phase in one request.
- For top entry, use `measured_top_entry_deposit` when available: cross at the lowest clear height, descend at fixed wrist, then open over supported space.
- For a roomy top opening, if neither the task nor a later action needs an exact pose, use a nearby measured clear point and keep the carry orientation. Release just above the lip or contents when the payload can settle inside and the hand can withdraw. `direct_release` in `placement_centers_world` suggests where to look, not a collision check.
- For side entry, check the entire tool and payload against the measured sill, sides, and ceiling. Prefer a compatible grasp; otherwise, consider supported staging and pushing when permitted.
- For side entry before closure, release once at least half the main body is inside and supported, with a clear withdrawal path. Ignore the handle for deposit acceptance.
- If the receptacle moves or its geometry becomes stale, reacquire its geometry before landing. Treat `container_placement_guard` as diagnostic feedback, not proof of collision or failure. Reassess suspected slip before continuing.
- For a constrained or unresolved fit, use the nearest clear fit. Use `placement_centers_world`, check unresolved fits with wrist depth, and subtract the payload-to-TCP offset (payload minus TCP) for release. Centering is a preference, not a universal requirement.
- After verified placement, operate the door or drawer without pushing or reorienting the payload. If `post_release_verification` requests another view, observe without contact.
