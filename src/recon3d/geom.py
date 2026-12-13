"""Poses, projection, and similarity alignment."""

from __future__ import annotations

import cv2
import numpy as np


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (qw, qx, qy, qz) to a rotation matrix."""
    w, x, y, z = (float(v) for v in np.asarray(qvec, dtype=np.float64).reshape(4))
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    matrix, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return matrix


def to_rodrigues(matrix: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(matrix, dtype=np.float64))
    return rvec.reshape(3)


def rotation_angle_deg(matrix: np.ndarray) -> float:
    trace = float(np.trace(np.asarray(matrix, dtype=np.float64)))
    cosine = float(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def camera_center(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """World coordinates of the camera. X_cam = R X_world + t."""
    return -rotation.T @ np.asarray(translation, dtype=np.float64).reshape(3)


def optical_axis(rotation: np.ndarray) -> np.ndarray:
    """Camera +Z axis in world coordinates."""
    return rotation.T @ np.array([0.0, 0.0, 1.0])


def projection_matrix(k_matrix: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    extrinsic = np.hstack([rotation, np.asarray(translation, dtype=np.float64).reshape(3, 1)])
    return k_matrix @ extrinsic


def project_points(
    points: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    k_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points. Returns pixel coordinates and camera-frame depth."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    camera = (rotation @ points.T).T + np.asarray(translation, dtype=np.float64).reshape(1, 3)
    depth = camera[:, 2]
    homogeneous = (k_matrix @ camera.T).T
    pixels = homogeneous[:, :2] / np.clip(homogeneous[:, 2:3], 1e-12, None)
    return pixels, depth


def scale_intrinsics(k_matrix: np.ndarray, src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> np.ndarray:
    sx = dst_wh[0] / src_wh[0]
    sy = dst_wh[1] / src_wh[1]
    scaled = np.array(k_matrix, dtype=np.float64, copy=True)
    scaled[0, 0] *= sx
    scaled[0, 2] *= sx
    scaled[1, 1] *= sy
    scaled[1, 2] *= sy
    return scaled


def umeyama(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity that maps src onto dst: dst ≈ scale * R @ src + t.

    src and dst are corresponding points, shape (N, 3), N >= 3.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("umeyama needs at least 3 corresponding points")
    count = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    covariance = (dst_c.T @ src_c) / count
    u_mat, singular, vt_mat = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0:
        sign[2, 2] = -1.0
    rotation = u_mat @ sign @ vt_mat
    if with_scale:
        variance = float(np.sum(src_c**2) / count)
        scale = float(np.trace(np.diag(singular) @ sign) / variance) if variance > 0 else 1.0
    else:
        scale = 1.0
    translation = dst_mean - scale * (rotation @ src_mean)
    return scale, rotation, translation


def apply_sim3(points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return (scale * (rotation @ points.T)).T + np.asarray(translation, dtype=np.float64).reshape(1, 3)


def apply_rigid(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return apply_sim3(points, 1.0, rotation, translation)


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _scale, rotation, translation = umeyama(src, dst, with_scale=False)
    return rotation, translation


def voxel_downsample(
    points: np.ndarray,
    voxel: float,
    colors: np.ndarray | None = None,
    extra: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Average points that fall in the same voxel. extra is (N,) or (N, C)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        empty_c = None if colors is None else np.zeros((0, 3), dtype=np.uint8)
        empty_e = None if extra is None else np.zeros((0, *np.asarray(extra).shape[1:]))
        return points, empty_c, empty_e
    keys = np.floor(points / voxel).astype(np.int64)
    keys = np.ascontiguousarray(keys)
    packed = keys.view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel()
    _unique, index, inverse = np.unique(packed, return_index=True, return_inverse=True)
    sums = np.zeros((len(index), 3), dtype=np.float64)
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse).astype(np.float64)
    centers = sums / counts[:, None]
    out_colors = None
    if colors is not None:
        colors = np.asarray(colors)
        color_sums = np.zeros((len(index), colors.shape[1]), dtype=np.float64)
        np.add.at(color_sums, inverse, colors.astype(np.float64))
        out_colors = np.clip(np.round(color_sums / counts[:, None]), 0, 255).astype(np.uint8)
    out_extra = None
    if extra is not None:
        extra_arr = np.asarray(extra, dtype=np.float64)
        if extra_arr.ndim == 1:
            extra_sums = np.zeros(len(index), dtype=np.float64)
            np.add.at(extra_sums, inverse, extra_arr)
            out_extra = extra_sums / counts
        else:
            extra_sums = np.zeros((len(index), extra_arr.shape[1]), dtype=np.float64)
            np.add.at(extra_sums, inverse, extra_arr)
            out_extra = extra_sums / counts[:, None]
    return centers, out_colors, out_extra
