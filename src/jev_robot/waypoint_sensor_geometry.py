"""Task-independent geometry from aligned RGB-D; no scene model or task labels."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SURFACE_PLANE_INLIER_M = .002


def mask_window(mask):
    """Return the exact nonzero bounding window of a Boolean image."""
    import cv2

    if not mask.size:
        return np.s_[0:0, 0:0]
    x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
    return np.s_[y:y + height, x:x + width]


def coherent_depth_mask(mask, cloud, *, minimum_points=30, anchors=None):
    """Remove small disconnected depth islands only with dominant measured support.

    Image adjacency alone joins foreground to background at a mask edge. Require
    adjacent pixels to be close in 3-D as well. Keep ALL substantial components;
    neither choose the nearest object nor manufacture depth inside mask holes.
    Sparse multiview correspondences and ambiguous fragmented masks are retained
    and explicitly reported, rather than silently selecting one interpretation.
    During identity refresh, optional trusted current pixels anchor components;
    disconnected surfaces cannot acquire identity from image overlap alone.
    """
    valid = np.array(mask, dtype=bool, copy=True)
    window = mask_window(valid)
    rows, columns = np.nonzero(valid[window])
    rows += window[0].start
    columns += window[1].start
    finite = np.isfinite(cloud[rows, columns]).all(axis=1)
    valid[rows[~finite], columns[~finite]] = False
    rows, columns = rows[finite], columns[finite]
    count = len(rows)
    quality = {"input_depth_points": count, "rejected_depth_points": 0,
               "status": "insufficient" if count < minimum_points else "unfiltered"}
    if count < minimum_points:
        return valid, quality
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    local = valid[y0:y1, x0:x1]
    points = cloud[y0:y1, x0:x1]
    indices = np.full(local.shape, -1, dtype=np.int32)
    indices[local] = np.arange(count)
    sources, targets = [], []
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        adjacent = local[a] & local[b]
        distances = np.linalg.norm(points[a][adjacent] - points[b][adjacent], axis=1)
        # Adapt to sampling resolution, but do not let a few silhouette jumps
        # raise the continuity threshold for the rest of the mask.
        spacing = np.median(distances) if len(distances) else 0.
        connected = distances <= max(.004, 4. * spacing)
        sources.append(indices[a][adjacent][connected])
        targets.append(indices[b][adjacent][connected])
    source, target = np.concatenate(sources), np.concatenate(targets)
    graph = coo_matrix((np.ones(len(source), dtype=np.uint8), (source, target)), shape=(count, count))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    substantial = sizes >= minimum_points
    if anchors is not None:
        anchored = np.asarray(anchors, dtype=bool)[rows, columns]
        anchor_counts = np.bincount(labels[anchored], minlength=len(sizes))
        supported = substantial & (anchor_counts >= 8)
        keep = supported[labels]
        cleaned = np.zeros_like(valid)
        cleaned[rows[keep], columns[keep]] = True
        quality.update(status="anchored" if keep.any() else "unanchored",
                       substantial_components=int(substantial.sum()),
                       anchored_components=int(supported.sum()),
                       anchor_depth_points=int(anchored.sum()),
                       rejected_depth_points=int(count - keep.sum()))
        return cleaned, quality
    keep = substantial[labels]
    quality["substantial_components"] = int(substantial.sum())
    if keep.sum() >= .8 * count:
        cleaned = np.zeros_like(valid)
        cleaned[rows[keep], columns[keep]] = True
        quality.update(status="coherent", rejected_depth_points=int(count - keep.sum()))
        return cleaned, quality
    quality["status"] = "fragmented_unresolved"
    return valid, quality


def spatial_surface_samples(points, maximum=48):
    """Cover measured extremities and patches instead of sampling image rows."""
    points = np.asarray(points)
    if len(points) <= maximum:
        return points.copy()
    # Bound work on high-resolution images; always retain every axis extremum.
    candidates = np.unique(np.r_[np.linspace(0, len(points) - 1, min(2048, len(points))).astype(int),
                                 points.argmin(axis=0), points.argmax(axis=0)])
    values = points[candidates]
    selected = list(dict.fromkeys([*values.argmin(axis=0), *values.argmax(axis=0)]))
    distances = np.full(len(values), np.inf)
    for index in selected:
        distances = np.minimum(distances, np.sum((values - values[index]) ** 2, axis=1))
    while len(selected) < maximum:
        distances[selected] = -1.
        index = int(distances.argmax())
        selected.append(index)
        distances = np.minimum(distances, np.sum((values - values[index]) ** 2, axis=1))
    return values[selected]


def _coverage_rows(points, low, high):
    cells = np.floor((points - low) / np.maximum(high - low, 1e-9) * 6).astype(int)
    cells = np.clip(cells, 0, 5)
    counts = np.zeros((6, 6), int)
    np.add.at(counts, (cells[:, 1], cells[:, 0]), 1)
    return ["".join("1" if count >= 3 else "0" for count in row) for row in counts]


def samples_over_observed_patch(points, plane):
    """Select points whose world XY falls in a sampled cell of the plane."""
    bounds = np.asarray(plane.get("bounds_world_m"), dtype=float)
    rows = plane.get("xy_observed_rows_y_low_to_high", ())
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all() or bounds[1, 2] < bounds[0, 2]
            or np.any(bounds[1, :2] <= bounds[0, :2])
            or not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows)):
        return points[:0]
    offset = (points[:, :2] - bounds[0, :2]) / np.ptp(bounds[:, :2], axis=0)
    inside = np.all((offset >= 0.) & (offset <= 1.), axis=1)
    size = np.array([len(rows[0]), len(rows)])
    cells = np.minimum((offset[inside] * size).astype(int), size - 1)
    observed = np.array([rows[y][x] == "1" for x, y in cells], dtype=bool)
    return points[inside][observed]


def plane_sample_relation(points, plane):
    """Algebraic patch diagnostics, never an occupied volume or clearance proof."""
    points = np.asarray(points, dtype=float)
    center = np.asarray(plane.get("point_world_m", []), dtype=float)
    normal = np.asarray(plane.get("normal_world", []), dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or center.shape != (3,) or normal.shape != (3,)
            or not all(np.isfinite(value).all() for value in (points, center, normal))
            or np.linalg.norm(normal) < 1e-12):
        return None
    normal = normal / np.linalg.norm(normal)
    distance = (points - center) @ normal
    result = {"signed_distance_range_m": [float(distance.min()), float(distance.max())],
              "projection_bounds_overlap": None}
    axes = np.asarray(plane.get("tangent_axes_world", []), dtype=float)
    bounds = np.asarray(plane.get("bounds_plane_m", []), dtype=float)
    if (axes.shape == (2, 3) and bounds.shape == (2, 2)
            and np.isfinite(axes).all() and np.isfinite(bounds).all()
            and np.all(bounds[0] <= bounds[1])
            and np.allclose(axes @ axes.T, np.eye(2), atol=1e-6)
            and np.allclose(axes @ normal, 0., atol=1e-6)):
        projected = (points - center) @ axes.T
        result["projection_bounds_overlap"] = bool(np.all(projected.max(axis=0) >= bounds[0])
                                                     and np.all(projected.min(axis=0) <= bounds[1]))
    return result


def measured_surface_planes(mask, cloud, *, maximum=2):
    """Find observed planar patches of any orientation, independent of semantics.

    A plane's bounds/coverage describe observed support only. Gaps in a raster
    remain unobserved: neither its bounding rectangle nor the fitted plane is a
    complete support, container interior, traversable region or collision model.
    """
    rows, columns = np.nonzero(mask)
    if len(rows) < 30:
        return []
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    p, m = cloud[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    if min(m.shape) < 3:
        return []
    dx, dy = p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1]
    good = (m[1:-1, 1:-1] & m[1:-1, 2:] & m[1:-1, :-2] & m[2:, 1:-1] & m[:-2, 1:-1])
    normals = np.cross(dx, dy)
    lengths = np.linalg.norm(normals, axis=2)
    good &= np.isfinite(normals).all(axis=2) & (lengths > 1e-12)
    points, normals = p[1:-1, 1:-1][good], normals[good] / lengths[good, None]
    if len(points) < 30:
        return []
    sample = np.linspace(0, len(points) - 1, min(2048, len(points))).astype(int)
    candidates, directions = points[sample], normals[sample]
    remaining = np.ones(len(candidates), bool)
    result = []
    for _ in range(maximum):
        available = np.flatnonzero(remaining)
        if len(available) < 30:
            break
        hypotheses = available[np.linspace(0, len(available) - 1, min(32, len(available))).astype(int)]
        n = directions[hypotheses]
        offsets = np.sum(n * candidates[hypotheses], axis=1)
        distances = np.abs(candidates @ n.T - offsets)
        aligned = np.abs(directions @ n.T) >= .98
        votes = (distances <= SURFACE_PLANE_INLIER_M) & aligned & remaining[:, None]
        best = int(votes.sum(axis=0).argmax())
        selected = votes[:, best]
        # Removed dominant surfaces must not suppress a smaller measured patch.
        if selected.sum() < max(30, .05 * len(available)):
            break
        center = candidates[selected].mean(axis=0)
        eigenvalues, axes = np.linalg.eigh(np.cov(candidates[selected] - center, rowvar=False, ddof=0))
        # A nearly collinear patch does not define a plane.
        if eigenvalues[1] <= 1e-8:
            remaining[selected] = False
            continue
        normal = axes[:, 0]
        normal *= 1. if normal[np.abs(normal).argmax()] >= 0 else -1.
        inliers = ((np.abs((points - center) @ normal) <= SURFACE_PLANE_INLIER_M)
                   & (np.abs(normals @ normal) >= .98))
        observed = points[inliers]
        if len(observed) < 30:
            remaining[selected] = False
            continue
        center = observed.mean(axis=0)
        low, high = np.min(observed, axis=0), np.max(observed, axis=0)
        # Image differentials avoid arbitrary PCA rotation on near-square patches.
        tangent = dx[good][inliers].mean(axis=0)
        tangent -= (tangent @ normal) * normal
        tangent = tangent / np.linalg.norm(tangent) if np.linalg.norm(tangent) > 1e-12 else axes[:, 2]
        tangents = np.stack((tangent, np.cross(normal, tangent)))
        projected = (observed - center) @ tangents.T
        patch_low, patch_high = projected.min(axis=0), projected.max(axis=0)
        patch = {"point_world_m": center.tolist(), "normal_world": normal.tolist(),
                 "bounds_world_m": [low.tolist(), high.tolist()], "observed_points": len(observed),
                 "tangent_axes_world": tangents.tolist(),
                 "bounds_plane_m": [patch_low.tolist(), patch_high.tolist()],
                 "observed_rows_v_low_to_high": _coverage_rows(projected, patch_low, patch_high),
                 "residual_p95_m": float(np.percentile(np.abs((observed - center) @ normal), 95))}
        if abs(normal[2]) >= .95:
            patch["xy_observed_rows_y_low_to_high"] = _coverage_rows(observed[:, :2], low[:2], high[:2])
        result.append(patch)
        remaining &= ~((np.abs((candidates - center) @ normal) <= .003)
                       & (np.abs(directions @ normal) >= .98))
    return result
