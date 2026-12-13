"""One reconstruction: features, poses, then plane-sweep or MiDaS fusion."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from recon3d.geom import apply_sim3, camera_center, rotation_angle_deg, umeyama
from recon3d.mono import MidasSmall, fuse_monocular
from recon3d.mvs import plane_sweep
from recon3d.sfm import (
    detect_features,
    feature_norm,
    match_pairs,
    neighbor_pairs,
    reconstruct,
    triangulate_known_poses,
    verify_matches,
)


def run_reconstruction(
    images: list[np.ndarray],
    k_matrices: list[np.ndarray],
    *,
    feature: str = "sift",
    method: str = "plane_sweep",
    gt_rotations: list[np.ndarray] | None = None,
    gt_translations: list[np.ndarray] | None = None,
    use_gt_poses: bool = False,
    max_keypoints: int = 2500,
    pair_window: int = 3,
    n_depths: int = 32,
    voxel: float = 0.01,
    stride: int = 2,
    midas_path: str | Path | None = None,
    midas_model: MidasSmall | None = None,
) -> dict:
    started = time.perf_counter()
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    keypoints, descriptors = detect_features(images, feature, max_keypoints)
    timings["features_s"] = time.perf_counter() - t0
    pairs = neighbor_pairs(len(images), window=pair_window)
    t0 = time.perf_counter()
    raw = match_pairs(descriptors, pairs, feature_norm(feature))
    verified = verify_matches(keypoints, k_matrices, raw)
    timings["match_s"] = time.perf_counter() - t0

    pose_error = None
    if use_gt_poses:
        if gt_rotations is None or gt_translations is None:
            raise ValueError("use_gt_poses requires the dataset rotations and translations")
        rotations = list(gt_rotations)
        translations = list(gt_translations)
        registered = [True] * len(images)
        t0 = time.perf_counter()
        sparse = triangulate_known_poses(keypoints, k_matrices, rotations, translations, verified)
        timings["sparse_s"] = time.perf_counter() - t0
        sfm_stats = {
            "n_registered": len(images),
            "n_points": int(len(sparse)),
            "reproj_median_px": None,
            "reproj_mean_px": None,
            "init_pair": None,
            "seconds": timings["sparse_s"],
        }
    else:
        t0 = time.perf_counter()
        sfm = reconstruct(keypoints, k_matrices, verified)
        timings["sfm_s"] = time.perf_counter() - t0
        rotations = sfm["R"]
        translations = sfm["t"]
        registered = sfm["registered"]
        sparse = sfm["points"]
        sfm_stats = {
            "n_registered": sfm["n_registered"],
            "n_points": sfm["n_points"],
            "reproj_median_px": sfm["reproj_median_px"],
            "reproj_mean_px": sfm["reproj_mean_px"],
            "init_pair": sfm["init_pair"],
            "seconds": sfm["seconds"],
        }
        if gt_rotations is not None and gt_translations is not None and sfm["n_registered"] >= 3:
            pose_error = pose_error_against_gt(rotations, translations, gt_rotations, gt_translations)

    active = [index for index, ok in enumerate(registered) if ok and rotations[index] is not None]
    sim3 = None
    if (
        not use_gt_poses
        and pose_error is not None
        and pose_error["n_cameras"] >= 3
        and pose_error["scale"] > 0
    ):
        sim3 = {
            "scale": pose_error["scale"],
            "R": pose_error["R"],
            "t": pose_error["t"],
        }

    t0 = time.perf_counter()
    if method == "plane_sweep":
        dense = plane_sweep(
            images,
            rotations,
            translations,
            k_matrices,
            sparse,
            n_depths=n_depths,
            stride=stride,
            voxel=voxel,
        )
    elif method == "midas":
        model = midas_model or MidasSmall(midas_path)
        dense = fuse_monocular(
            model,
            images,
            rotations,
            translations,
            k_matrices,
            sparse,
            stride=max(stride, 3),
            voxel=voxel,
        )
    else:
        raise ValueError(method)
    timings["dense_s"] = time.perf_counter() - t0
    points = dense["points"]
    colors = dense["colors"]
    if sim3 is not None and len(points):
        points = apply_sim3(points, sim3["scale"], sim3["R"], sim3["t"])
    timings["total_s"] = time.perf_counter() - started
    return {
        "points": points,
        "colors": colors,
        "depth_maps": dense.get("depth_maps", []),
        "rotations": rotations,
        "translations": translations,
        "registered": registered,
        "active": active,
        "sparse_count": int(len(sparse)),
        "sfm": sfm_stats,
        "pose_error": _jsonable_pose(pose_error),
        "sim3": None
        if sim3 is None
        else {"scale": sim3["scale"], "R": sim3["R"].tolist(), "t": sim3["t"].tolist()},
        "timings": timings,
        "n_keypoints": [int(len(item)) for item in keypoints],
        "n_verified_pairs": len(verified),
        "n_points_raw": int(dense.get("n_points_raw", len(points))),
        "n_aligned_views": dense.get("n_aligned_views"),
    }


def pose_error_against_gt(est_r, est_t, gt_r, gt_t) -> dict:
    """Sim(3) from estimated camera centers onto the dataset centers, then rotation error.

    The similarity is fit to camera centers only, not to the laser scan.
    """
    src = []
    dst = []
    indices = []
    for index, (rotation, translation) in enumerate(zip(est_r, est_t, strict=True)):
        if rotation is None or translation is None:
            continue
        src.append(camera_center(rotation, translation))
        dst.append(camera_center(gt_r[index], gt_t[index]))
        indices.append(index)
    if len(src) < 3:
        return {"n_cameras": len(src), "scale": None, "rotation_median_deg": None, "center_rmse": None}
    scale, rotation, translation = umeyama(np.stack(src), np.stack(dst), with_scale=True)
    aligned = apply_sim3(np.stack(src), scale, rotation, translation)
    center_rmse = float(np.sqrt(np.mean(np.sum((aligned - np.stack(dst)) ** 2, axis=1))))
    angles = []
    for index in indices:
        # Estimated world-to-camera, after the world is mapped by the similarity.
        # X_c = R_e X_e + t_e, X_e = R_align.T (X_o - t_align) / scale
        # R_aligned = R_e @ R_align.T
        r_aligned = est_r[index] @ rotation.T
        relative = gt_r[index] @ r_aligned.T
        angles.append(rotation_angle_deg(relative))
    return {
        "n_cameras": len(indices),
        "scale": float(scale),
        "R": rotation,
        "t": translation,
        "rotation_median_deg": float(np.median(angles)),
        "rotation_mean_deg": float(np.mean(angles)),
        "center_rmse": center_rmse,
    }


def _jsonable_pose(pose_error: dict | None) -> dict | None:
    if pose_error is None:
        return None
    out = dict(pose_error)
    if "R" in out and out["R"] is not None:
        out["R"] = np.asarray(out["R"]).tolist()
    if "t" in out and out["t"] is not None:
        out["t"] = np.asarray(out["t"]).tolist()
    return out
