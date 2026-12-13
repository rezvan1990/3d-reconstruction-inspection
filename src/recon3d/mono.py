"""MiDaS v2.1 small, run with OpenCV DNN, aligned to sparse metric depth.

The network output is a relative inverse depth (larger means closer). A
per-view scale and shift map it onto 1/z from triangulated points:

    1/z ≈ a * d_midas + b

Views with fewer than 15 anchors, or a non-positive scale, are skipped.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from recon3d.geom import project_points, voxel_downsample
from recon3d.mvs import _backproject


class MidasSmall:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.net = cv2.dnn.readNetFromONNX(self.path)

    def inverse_depth(self, bgr: np.ndarray) -> np.ndarray:
        height, width = bgr.shape[:2]
        scale = 256.0 / max(height, width)
        resized_w = max(1, int(round(width * scale)))
        resized_h = max(1, int(round(height * scale)))
        resized = cv2.resize(bgr, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((256, 256, 3), dtype=np.uint8)
        canvas[:resized_h, :resized_w] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (256, 256), (0, 0, 0), swapRB=True, crop=False)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        blob = ((blob - mean) / std).astype(np.float32)
        self.net.setInput(blob)
        prediction = self.net.forward().reshape(256, 256)[:resized_h, :resized_w]
        return cv2.resize(prediction.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def fit_scale_shift(inverse_depth: np.ndarray, pixels: np.ndarray, z_metric: np.ndarray) -> np.ndarray | None:
    if len(z_metric) < 15:
        return None
    height, width = inverse_depth.shape
    xs = np.clip(np.rint(pixels[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(pixels[:, 1]).astype(int), 0, height - 1)
    samples = inverse_depth[ys, xs].astype(np.float64)
    target = 1.0 / np.asarray(z_metric, dtype=np.float64)
    keep = np.isfinite(samples) & np.isfinite(target) & (z_metric > 1e-4)
    if int(keep.sum()) < 15:
        return None
    design = np.stack([samples[keep], np.ones(int(keep.sum()))], axis=1)
    observed = target[keep]
    coef, *_ = np.linalg.lstsq(design, observed, rcond=None)
    residual = np.abs(design @ coef - observed)
    inliers = residual <= max(float(np.percentile(residual, 75)), 1e-8)
    if int(inliers.sum()) >= 10:
        coef, *_ = np.linalg.lstsq(design[inliers], observed[inliers], rcond=None)
    if not np.isfinite(coef).all() or float(coef[0]) <= 0:
        return None
    return coef


def metric_depth(inverse_depth: np.ndarray, coef: np.ndarray) -> np.ndarray:
    disparity = coef[0] * inverse_depth.astype(np.float64) + coef[1]
    depth = np.full(inverse_depth.shape, np.nan, dtype=np.float32)
    valid = disparity > 1e-4
    depth[valid] = (1.0 / disparity[valid]).astype(np.float32)
    return depth


def fuse_monocular(
    model: MidasSmall,
    images: list[np.ndarray],
    rotations: list[np.ndarray | None],
    translations: list[np.ndarray | None],
    k_matrices: list[np.ndarray],
    sparse_points: np.ndarray,
    stride: int = 4,
    voxel: float = 0.01,
) -> dict:
    depth_maps: list[np.ndarray] = []
    n_aligned = 0
    for index, image in enumerate(images):
        if rotations[index] is None or len(sparse_points) == 0:
            depth_maps.append(np.full(image.shape[:2], np.nan, dtype=np.float32))
            continue
        pixels, z_values = project_points(sparse_points, rotations[index], translations[index], k_matrices[index])
        height, width = image.shape[:2]
        inside = (
            (z_values > 0)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        inverse = model.inverse_depth(image)
        coef = fit_scale_shift(inverse, pixels[inside], z_values[inside])
        if coef is None:
            depth_maps.append(np.full(image.shape[:2], np.nan, dtype=np.float32))
            continue
        n_aligned += 1
        depth_maps.append(metric_depth(inverse, coef))
    # Reuse the plane-sweep backprojection. Neighbors are unused there.
    dummy_neighbors = [[] for _ in images]
    del dummy_neighbors
    points, colors = _backproject(images, depth_maps, rotations, translations, k_matrices, stride)
    if len(points) == 0:
        fused = points
        fused_colors = colors
    else:
        fused, fused_colors, _extra = voxel_downsample(points, voxel, colors)
        if fused_colors is None:
            fused_colors = np.full((len(fused), 3), 180, dtype=np.uint8)
    return {
        "points": fused,
        "colors": fused_colors,
        "depth_maps": depth_maps,
        "n_aligned_views": n_aligned,
        "n_points_raw": int(len(points)),
        "n_points": int(len(fused)),
    }
