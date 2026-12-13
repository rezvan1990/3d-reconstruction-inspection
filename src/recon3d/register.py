"""Normals, FPFH, RANSAC, and point-to-plane ICP."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from recon3d.geom import apply_rigid, kabsch, rotation_angle_deg, voxel_downsample


def estimate_normals(points: np.ndarray, k: int = 16, outward_from: np.ndarray | None = None) -> np.ndarray:
    """PCA normals. If outward_from is set, the normal points away from that point."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < k:
        return np.zeros_like(points)
    tree = cKDTree(points)
    _dist, index = tree.query(points, k=k)
    neighbors = points[index] - points[:, None, :]
    covariance = np.einsum("nki,nkj->nij", neighbors, neighbors)
    _values, vectors = np.linalg.eigh(covariance)
    normals = vectors[:, :, 0]
    if outward_from is None:
        outward_from = points.mean(axis=0)
    outward_from = np.asarray(outward_from, dtype=np.float64).reshape(1, 3)
    flip = np.sum((points - outward_from) * normals, axis=1) < 0
    normals[flip] *= -1.0
    return normals


def orient_towards(points: np.ndarray, normals: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Flip each normal so it points toward the nearest target point (a camera center)."""
    tree = cKDTree(np.asarray(targets, dtype=np.float64).reshape(-1, 3))
    _dist, index = tree.query(points)
    direction = targets[index] - points
    flip = np.sum(direction * normals, axis=1) < 0
    out = normals.copy()
    out[flip] *= -1.0
    return out


def fpfh(points: np.ndarray, normals: np.ndarray, radius: float, bins: int = 11) -> np.ndarray:
    tree = cKDTree(points)
    neighbors = tree.query_ball_point(points, radius)
    spfh = np.zeros((len(points), 3 * bins), dtype=np.float64)
    for index, nbrs in enumerate(neighbors):
        nbrs = [j for j in nbrs if j != index]
        if len(nbrs) < 3:
            continue
        hist = _spfh_one(points[index], normals[index], points[nbrs], normals[nbrs], bins)
        spfh[index] = hist
    fpfh_desc = spfh.copy()
    for index, nbrs in enumerate(neighbors):
        nbrs = [j for j in nbrs if j != index]
        if not nbrs:
            continue
        dist = np.linalg.norm(points[nbrs] - points[index], axis=1)
        weight = 1.0 / np.maximum(dist, 1e-8)
        weight /= weight.sum()
        fpfh_desc[index] = spfh[index] + weight @ spfh[nbrs]
    norms = np.linalg.norm(fpfh_desc, axis=1, keepdims=True)
    return fpfh_desc / np.maximum(norms, 1e-12)


def global_register(
    source: np.ndarray,
    target: np.ndarray,
    *,
    voxel: float,
    feature_radius: float,
    inlier_thresh: float,
    iterations: int = 400,
    seed: int = 0,
    symmetry: bool = False,
    fine_thresh: float | None = None,
) -> dict:
    """FPFH RANSAC with several hypotheses, each scored by coarse-to-fine ICP.

    When ``symmetry`` is set, 180 degree flips about the target's principal
    axes are scored too. Among hypotheses whose inlier ratio is at least 0.45,
    the one with the smaller 90th-percentile residual wins. A flat plate can
    match about as many points after a 180 degree flip, and the tail is what
    leaves the boss unmatched.
    """
    fine = float(inlier_thresh if fine_thresh is None else fine_thresh)
    src_d, _c, _e = voxel_downsample(source, voxel)
    dst_d, _c, _e = voxel_downsample(target, voxel)
    if len(src_d) < 20 or len(dst_d) < 20:
        return _failed(len(src_d), len(dst_d))
    rng = np.random.default_rng(seed)
    src_d = _cap(src_d, 2200, rng)
    dst_d = _cap(dst_d, 2200, rng)
    src_n = estimate_normals(src_d, k=12)
    dst_n = estimate_normals(dst_d, k=12)
    correspondences = _descriptor_matches(fpfh(src_d, src_n, feature_radius), fpfh(dst_d, dst_n, feature_radius))
    if len(correspondences) < 12:
        pool = []
    else:
        pool = _ransac_pool(src_d, dst_d, correspondences, inlier_thresh, iterations, rng)
    if symmetry and pool:
        pool = _with_symmetries(dst_d, pool)
    # The pose as given is one more start. On a repetitive scene FPFH matches
    # the wrong pipe. A moderate rigid motion is still inside a wide ICP basin,
    # so that start is refined with a threshold taken from the current gap.
    pool.append((np.eye(3), np.zeros(3), -1))
    opening = _opening_thresh(src_d, dst_d, inlier_thresh)
    best = None
    for rotation, translation, n_inliers in pool:
        coarse = opening if n_inliers < 0 else inlier_thresh
        refined_r, refined_t, fitness, rmse, p90 = _coarse_to_fine(
            source, target, rotation, translation, voxel, coarse, fine
        )
        candidate = {
            "ok": bool(fitness >= 0.45 and np.isfinite(rmse)),
            "R": refined_r,
            "t": refined_t,
            "rmse": float(rmse),
            "inlier_ratio": float(fitness),
            "p90_mm": float(p90),
            "n_correspondences": int(len(correspondences)),
            "n_ransac_inliers": int(max(n_inliers, 0)),
            "n_source": int(len(src_d)),
            "n_target": int(len(dst_d)),
            "icp_residual": float(rmse),
            "n_hypotheses": len(pool),
        }
        # Above the fitness gate, the tail breaks a plate flip: both poses
        # match the flat faces, and the boss only shows up in the far residual.
        # Below the gate, a repetitive scene makes that tail meaningless, and
        # the higher inlier ratio is the one ICP actually recovered.
        if fitness >= 0.45:
            rank = (True, -p90, fitness)
        else:
            rank = (False, fitness, -p90)
        if best is None:
            best_rank = None
        elif best["inlier_ratio"] >= 0.45:
            best_rank = (True, -best["p90_mm"], best["inlier_ratio"])
        else:
            best_rank = (False, best["inlier_ratio"], -best["p90_mm"])
        if best is None or rank > best_rank:
            best = candidate
    return best if best is not None else _failed(len(src_d), len(dst_d), n_correspondences=len(correspondences))


def _opening_thresh(source: np.ndarray, target: np.ndarray, floor: float) -> float:
    """First ICP threshold for the pose as given.

    FPFH starts are refined at ``floor``. The unaligned start needs a wider
    gate when the median gap is larger than that, capped at twice the floor
    so a bad init cannot pull a small object across the whole scene.
    """
    if len(source) < 20 or len(target) < 20:
        return float(floor)
    sample = _cap(source, 1500, np.random.default_rng(2))
    distances, _idx = cKDTree(target).query(sample)
    gap = float(np.median(distances))
    return float(min(max(floor, gap), floor * 2.0))


def _coarse_to_fine(source, target, rotation, translation, voxel, coarse_thresh, fine_thresh):
    stages = (
        (voxel, coarse_thresh, 12),
        (max(voxel * 0.5, fine_thresh), max(fine_thresh * 2.0, coarse_thresh * 0.5), 12),
        (max(voxel * 0.25, fine_thresh * 0.5), fine_thresh, 16),
    )
    last_src = source
    last_dst = target
    for stage_voxel, thresh, iters in stages:
        last_src, _c1, _e1 = voxel_downsample(source, stage_voxel)
        last_dst, _c2, _e2 = voxel_downsample(target, stage_voxel)
        if len(last_src) < 15 or len(last_dst) < 15:
            continue
        rng = np.random.default_rng(0)
        last_src = _cap(last_src, 3000, rng)
        last_dst = _cap(last_dst, 3000, rng)
        normals = estimate_normals(last_dst, k=12)
        rotation, translation, _residual = _icp(
            last_src, last_dst, normals, rotation, translation, thresh, iterations=iters, shrink=False
        )
    # Score against the voxel cloud, not the 3000-point RANSAC sample. A room
    # sampled down to 3000 points has holes larger than the inlier threshold,
    # so a correct pose looks like a failure.
    eval_voxel = max(voxel * 0.5, fine_thresh)
    eval_src, _c1, _e1 = voxel_downsample(source, eval_voxel)
    eval_dst, _c2, _e2 = voxel_downsample(target, eval_voxel)
    rng = np.random.default_rng(1)
    eval_src = _cap(eval_src, 8000, rng)
    # Keep the target dense. Capping a room to a few thousand points opens
    # holes wider than the inlier threshold and a correct pose scores as a miss.
    eval_dst = _cap(eval_dst, 80000, rng)
    tree = cKDTree(eval_dst)
    distances, _idx = tree.query(apply_rigid(eval_src, rotation, translation))
    fitness = float(np.mean(distances < fine_thresh))
    # The 90th percentile sees a boss that a 180 degree flip leaves unmatched.
    # Inlier ratio alone does not: the flat faces still agree.
    p90 = float(np.percentile(distances, 90))
    rmse = float(np.sqrt(np.mean(np.minimum(distances, fine_thresh * 4.0) ** 2)))
    return rotation, translation, fitness, rmse, p90


def _ransac_pool(src, dst, correspondences, thresh, iterations, rng, keep: int = 6):
    tree = cKDTree(dst)
    n_corr = len(correspondences)
    found: list[tuple[int, np.ndarray, np.ndarray]] = []
    best = 0
    best_pack: tuple[np.ndarray, np.ndarray, int] | None = None
    for _ in range(iterations):
        pick = correspondences[rng.choice(n_corr, size=3, replace=False)]
        a = src[pick[:, 0]]
        b = dst[pick[:, 1]]
        if _colinear(a) or _colinear(b):
            continue
        rotation, translation = kabsch(a, b)
        distances, _idx = tree.query(apply_rigid(src, rotation, translation))
        count = int(np.sum(distances < thresh))
        if count > best:
            best = count
            best_pack = (rotation, translation, count)
        if count >= max(30, int(0.15 * len(src))):
            found.append((count, rotation, translation))
    found.sort(key=lambda item: item[0], reverse=True)
    pool: list[tuple[np.ndarray, np.ndarray, int]] = []
    for count, rotation, translation in found:
        if count < 0.55 * best:
            continue
        if any(rotation_angle_deg(rotation @ kept[0].T) < 20.0 for kept in pool):
            continue
        pool.append((rotation, translation, count))
        if len(pool) == keep:
            break
    if not pool and found:
        count, rotation, translation = found[0]
        pool.append((rotation, translation, count))
    # A partial overlap can sit under the 15% gate for every sample. Keep the
    # best rigid hypothesis anyway so ICP still has a start.
    if not pool and best_pack is not None:
        pool.append(best_pack)
    return pool


def _with_symmetries(target: np.ndarray, pool: list[tuple[np.ndarray, np.ndarray, int]]):
    center = target.mean(axis=0)
    _values, axes = np.linalg.eigh(np.cov(target.T))
    extra = list(pool)
    for rotation, translation, count in pool[:2]:
        for axis in axes.T:
            axis = axis / max(np.linalg.norm(axis), 1e-8)
            turn = _rodrigues_small(axis * np.pi)
            # X' = turn (R X + t - center) + center
            extra.append((turn @ rotation, turn @ (translation - center) + center, count))
    return extra


def _spfh_one(point, normal, nbr_points, nbr_normals, bins: int) -> np.ndarray:
    delta = nbr_points - point
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    dist = np.maximum(dist, 1e-12)
    u_axis = np.repeat(normal.reshape(1, 3), len(nbr_points), axis=0)
    v_axis = np.cross(u_axis, delta / dist)
    v_norm = np.linalg.norm(v_axis, axis=1, keepdims=True)
    good = (v_norm.ravel() > 1e-8)
    if int(good.sum()) < 3:
        return np.zeros(3 * bins)
    u_axis = u_axis[good]
    v_axis = v_axis[good] / v_norm[good]
    w_axis = np.cross(u_axis, v_axis)
    normals_q = nbr_normals[good]
    delta = delta[good]
    dist = dist[good]
    f1 = np.sum(v_axis * normals_q, axis=1)
    f2 = np.sum(u_axis * delta, axis=1) / dist.ravel()
    f3 = np.arctan2(np.sum(w_axis * normals_q, axis=1), np.sum(u_axis * normals_q, axis=1))
    hist = np.concatenate(
        [
            np.histogram(f1, bins=bins, range=(-1.0, 1.0))[0],
            np.histogram(f2, bins=bins, range=(-1.0, 1.0))[0],
            np.histogram(f3, bins=bins, range=(-np.pi, np.pi))[0],
        ]
    ).astype(np.float64)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def _descriptor_matches(src_f: np.ndarray, dst_f: np.ndarray, ratio: float = 0.9) -> np.ndarray:
    tree = cKDTree(dst_f)
    distances, index = tree.query(src_f, k=2)
    if index.ndim == 1:
        return np.zeros((0, 2), dtype=np.int32)
    good = (distances[:, 0] > 0) & (distances[:, 0] < ratio * distances[:, 1])
    src_idx = np.nonzero(good)[0]
    dst_idx = index[good, 0]
    return np.stack([src_idx, dst_idx], axis=1).astype(np.int32)


def _ransac(src, dst, correspondences, thresh, iterations, rng):
    best_inliers = 0
    best_r = np.eye(3)
    best_t = np.zeros(3)
    tree = cKDTree(dst)
    n_corr = len(correspondences)
    for _ in range(iterations):
        pick = correspondences[rng.choice(n_corr, size=3, replace=False)]
        a = src[pick[:, 0]]
        b = dst[pick[:, 1]]
        if _colinear(a) or _colinear(b):
            continue
        rotation, translation = kabsch(a, b)
        moved = apply_rigid(src, rotation, translation)
        distances, _idx = tree.query(moved)
        count = int(np.sum(distances < thresh))
        if count > best_inliers:
            best_inliers = count
            best_r = rotation
            best_t = translation
    return best_r, best_t, best_inliers


def _icp(src, dst, dst_normals, rotation, translation, thresh, iterations: int = 25, shrink: bool = True):
    tree = cKDTree(dst)
    residual = thresh
    floor = thresh
    for _ in range(iterations):
        moved = apply_rigid(src, rotation, translation)
        distances, index = tree.query(moved)
        keep = distances < thresh
        if int(keep.sum()) < 10:
            break
        p = moved[keep]
        q = dst[index[keep]]
        n = dst_normals[index[keep]]
        design = np.concatenate([np.cross(p, n), n], axis=1)
        observed = -np.sum((p - q) * n, axis=1)
        update, *_ = np.linalg.lstsq(design, observed, rcond=None)
        delta_r = _rodrigues_small(update[:3])
        delta_t = update[3:]
        rotation = delta_r @ rotation
        translation = delta_r @ translation + delta_t
        residual = float(np.sqrt(np.mean(distances[keep] ** 2)))
        if shrink:
            thresh = max(floor * 0.5, min(thresh, max(residual * 3.0, floor * 0.5)))
    return rotation, translation, residual


def _rodrigues_small(omega: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3)
    axis = omega / theta
    k = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def _colinear(points: np.ndarray) -> bool:
    area = np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0]))
    scale = np.linalg.norm(points[1] - points[0]) * np.linalg.norm(points[2] - points[0])
    return bool(scale < 1e-12 or area / scale < 1e-3)


def _cap(points: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) <= limit:
        return points
    choice = rng.choice(len(points), size=limit, replace=False)
    return points[choice]


def _failed(n_source: int, n_target: int, n_correspondences: int = 0) -> dict:
    return {
        "ok": False,
        "R": np.eye(3),
        "t": np.zeros(3),
        "rmse": None,
        "inlier_ratio": 0.0,
        "n_correspondences": int(n_correspondences),
        "n_ransac_inliers": 0,
        "n_source": int(n_source),
        "n_target": int(n_target),
        "icp_residual": None,
    }
