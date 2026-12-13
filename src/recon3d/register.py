"""Normals, FPFH, RANSAC, and point-to-plane ICP."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from recon3d.geom import apply_rigid, kabsch, voxel_downsample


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
) -> dict:
    """FPFH correspondences, 3-point RANSAC, then point-to-plane ICP.

    source is moved onto target. The returned transform maps original source points.
    """
    src_d, _c, _e = voxel_downsample(source, voxel)
    dst_d, _c, _e = voxel_downsample(target, voxel)
    if len(src_d) < 20 or len(dst_d) < 20:
        return _failed(len(src_d), len(dst_d))
    # Cap the descriptor cloud. RANSAC does not need every voxel.
    rng = np.random.default_rng(seed)
    src_d = _cap(src_d, 1800, rng)
    dst_d = _cap(dst_d, 1800, rng)
    src_n = estimate_normals(src_d, k=12)
    dst_n = estimate_normals(dst_d, k=12)
    src_f = fpfh(src_d, src_n, feature_radius)
    dst_f = fpfh(dst_d, dst_n, feature_radius)
    correspondences = _descriptor_matches(src_f, dst_f)
    if len(correspondences) < 12:
        return _failed(len(src_d), len(dst_d), n_correspondences=len(correspondences))
    rotation, translation, inliers = _ransac(
        src_d, dst_d, correspondences, inlier_thresh, iterations, rng
    )
    # _icp returns the full source-to-target pose, not a delta.
    rotation, translation, residual = _icp(src_d, dst_d, dst_n, rotation, translation, inlier_thresh)
    fine_src, _c1, _e1 = voxel_downsample(source, max(voxel * 0.5, 1e-6))
    fine_dst, _c2, _e2 = voxel_downsample(target, max(voxel * 0.5, 1e-6))
    fine_src = _cap(fine_src, 4000, rng)
    fine_dst = _cap(fine_dst, 4000, rng)
    fine_normals = estimate_normals(fine_dst, k=12)
    rotation, translation, residual = _icp(
        fine_src,
        fine_dst,
        fine_normals,
        rotation,
        translation,
        max(inlier_thresh * 0.6, residual if residual else inlier_thresh),
        iterations=20,
    )
    transformed = apply_rigid(fine_src, rotation, translation)
    tree = cKDTree(fine_dst)
    distances, _idx = tree.query(transformed)
    inlier_ratio = float(np.mean(distances < inlier_thresh))
    return {
        "ok": bool(inlier_ratio > 0.05 and np.isfinite(residual)),
        "R": rotation,
        "t": translation,
        "rmse": float(np.sqrt(np.mean(distances**2))),
        "inlier_ratio": inlier_ratio,
        "n_correspondences": int(len(correspondences)),
        "n_ransac_inliers": int(inliers),
        "n_source": int(len(src_d)),
        "n_target": int(len(dst_d)),
        "icp_residual": float(residual),
    }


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


def _icp(src, dst, dst_normals, rotation, translation, thresh, iterations: int = 25):
    tree = cKDTree(dst)
    residual = thresh
    for _ in range(iterations):
        moved = apply_rigid(src, rotation, translation)
        distances, index = tree.query(moved)
        keep = distances < thresh
        if int(keep.sum()) < 10:
            break
        p = moved[keep]
        q = dst[index[keep]]
        n = dst_normals[index[keep]]
        # (p - q) · n + (p × n) · w + n · dt = 0
        design = np.concatenate([np.cross(p, n), n], axis=1)
        observed = -np.sum((p - q) * n, axis=1)
        update, *_ = np.linalg.lstsq(design, observed, rcond=None)
        delta_r = _rodrigues_small(update[:3])
        delta_t = update[3:]
        rotation = delta_r @ rotation
        translation = delta_r @ translation + delta_t
        residual = float(np.sqrt(np.mean(distances[keep] ** 2)))
        thresh = max(thresh * 0.95, residual * 3.0)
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
