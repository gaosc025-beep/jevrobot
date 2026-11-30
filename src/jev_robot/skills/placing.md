# Placing Into a Receptacle

- Plan each continuous phase in one request.
- For top entry, use `measured_top_entry_deposit` when available: cross at a clear height, descend at fixed wrist, then open over supported space.
- For side entry, check the entire tool and payload against the measured sill, sides, and ceiling. Prefer a compatible grasp; otherwise, consider supported staging and pushing when permitted.
- For side entry before closure, release once at least half the main body is inside and supported, with a clear withdrawal path. Ignore the handle for deposit acceptance.
- If the receptacle moves or its geometry becomes stale, reacquire its geometry before landing. Treat `container_placement_guard` as diagnostic feedback, not proof of collision or failure. Reassess suspected slip before continuing.
- Center the payload on usable support, or the nearest clear fit. Use `placement_centers_world`, check unresolved fits with wrist depth, and subtract the payload-to-TCP offset (payload minus TCP) for release.
- After verified placement, operate the door or drawer without pushing or reorienting the payload. If `post_release_verification` requests another view, observe without contact.
