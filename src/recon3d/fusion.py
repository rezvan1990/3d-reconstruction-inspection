"""Fill plane-sweep holes with Depth Anything V2, then keep only consistent depths.

Each 64 px tile gets its own least-squares scale and shift onto the sweep.
A tile is used only when that fit lands within 40 mm of the sweep on the
pixels the sweep already has. New pixels must also reproject into a neighbor.
The sweep pixels themselves are not replaced. The fusion is a voxel union.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from recon3d.geom import voxel_downsample
from recon3d.mono import fit_scale_shift, metric_depth
from recon3d.mvs import _backproject, geometric_support, plane_sweep, select_neighbors
from recon3d.sfm import (
    detect_features,
    feature_norm,
    match_pairs,
    neighbor_pairs,
    triangulate_known_poses,
    verify_matches,
)


def fuse_views(
    images: list[np.ndarray],
    rotations: list[np.ndarray],
    translations: list[np.ndarray],
    k_matrices: list[np.ndarray],
    session,
    *,
    voxel: float = 0.01,
    n_depths: int = 48,
    tile: int = 64,
    max_fit_error: float = 0.04,
    min_agree: int = 1,
) -> dict:
    keypoints, descriptors = detect_features(images, "sift", 2000)
    pairs = neighbor_pairs(len(images), window=3)
    verified = verify_matches(
        keypoints, k_matrices, match_pairs(descriptors, pairs, feature_norm("sift"))
    )
    sparse = triangulate_known_poses(keypoints, k_matrices, rotations, translations, verified)
    sweep = plane_sweep(
        images,
        rotations,
        translations,
        k_matrices,
        sparse,
        n_depths=n_depths,
        stride=2,
        voxel=voxel,
    )
    filled, n_candidates = _fill_tiles(images, sweep["depth_maps"], session, tile, max_fit_error)
    neighbors = select_neighbors(rotations, translations, k=3)
    support = geometric_support(
        filled, rotations, translations, k_matrices, neighbors, pixel_thresh=2.0, rel_thresh=0.03
    )
    n_kept = 0
    for depth, base, counts in zip(filled, sweep["depth_maps"], support, strict=True):
        holes = ~np.isfinite(base) & np.isfinite(depth)
        depth[holes & (counts < min_agree)] = np.nan
        n_kept += int((holes & (counts >= min_agree)).sum())
    points, colors = _backproject(images, filled, rotations, translations, k_matrices, stride=2)
    if len(points):
        points, colors, _extra = voxel_downsample(points, voxel, colors)
    if colors is None:
        colors = np.zeros((len(points), 3), dtype=np.uint8)
    return {
        "points": points,
        "colors": colors,
        "depth_maps": filled,
        "n_points": int(len(points)),
        "n_sweep_points": int(sweep["n_points"]),
        "n_holes_kept": int(n_kept),
        "n_hole_candidates": int(n_candidates),
        "sparse_count": int(len(sparse)),
        "fusion": "voxel_union",
    }


def load_depth_anything(path: str | Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _relative_depth(session, bgr: np.ndarray) -> np.ndarray:
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    scale = 518.0 / max(height, width)
    resized_h = max(14, int(round(height * scale / 14.0) * 14))
    resized_w = max(14, int(round(width * scale / 14.0) * 14))
    resized = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    blob = ((resized - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    name = session.get_inputs()[0].name
    prediction = session.run(None, {name: blob})[0][0]
    return cv2.resize(prediction.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def _fill_tiles(images, sweep_maps, session, tile: int, max_fit_error: float):
    filled = []
    candidates = 0
    for bgr, depth in zip(images, sweep_maps, strict=True):
        inverse = _relative_depth(session, bgr)
        out = depth.copy()
        height, width = depth.shape
        for y0 in range(0, height, tile):
            for x0 in range(0, width, tile):
                mask = np.zeros((height, width), dtype=bool)
                mask[y0 : y0 + tile, x0 : x0 + tile] = True
                anchors = mask & np.isfinite(depth)
                if int(anchors.sum()) < 30:
                    continue
                ys, xs = np.where(anchors)
                coef = fit_scale_shift(
                    inverse, np.stack([xs, ys], axis=1).astype(np.float64), depth[ys, xs]
                )
                if coef is None:
                    continue
                metric = metric_depth(inverse, coef)
                if float(np.median(np.abs(metric[anchors] - depth[anchors]))) > max_fit_error:
                    continue
                holes = mask & ~np.isfinite(depth) & np.isfinite(metric)
                out[holes] = metric[holes]
                candidates += int(holes.sum())
        filled.append(out)
    return filled, candidates
