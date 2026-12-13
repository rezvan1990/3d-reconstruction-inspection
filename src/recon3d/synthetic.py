"""Controlled cameras and a textured plane, used by tests and the demo."""

from __future__ import annotations

import cv2
import numpy as np

from recon3d.geom import camera_center


def make_texture(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    block = 12
    for y in range(0, height, block):
        for x in range(0, width, block):
            color = rng.integers(0, 255, size=3, dtype=np.uint8)
            image[y : y + block, x : x + block] = color
    # A few high-contrast shapes so SIFT has stable corners.
    cv2.rectangle(image, (20, 20), (width // 3, height // 3), (255, 255, 255), 2)
    cv2.circle(image, (3 * width // 4, height // 2), min(width, height) // 8, (0, 0, 0), 2)
    cv2.line(image, (0, height // 2), (width - 1, height // 5), (255, 0, 0), 2)
    return image


def render_plane(
    k_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    texture: np.ndarray,
    plane_z: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Ray-cast a fronto-parallel plane z=plane_z. Texture covers the xy rectangle."""
    inv_k = np.linalg.inv(k_matrix)
    center = camera_center(rotation, translation)
    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    pixels = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1)
    dirs_cam = pixels @ inv_k.T
    dirs_world = dirs_cam @ rotation
    dz = dirs_world[:, :, 2]
    depth = np.divide(plane_z - center[2], dz, out=np.full_like(dz, np.nan), where=np.abs(dz) > 1e-8)
    hit = center.reshape(1, 1, 3) + depth[:, :, None] * dirs_world
    u = (hit[:, :, 0] - x_min) / (x_max - x_min)
    v = (hit[:, :, 1] - y_min) / (y_max - y_min)
    valid = (depth > 0) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    tex_h, tex_w = texture.shape[:2]
    map_x = (u * (tex_w - 1)).astype(np.float32)
    map_y = ((1.0 - v) * (tex_h - 1)).astype(np.float32)
    warped = cv2.remap(texture, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[valid] = warped[valid]
    return image


def look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera pose. World +Y is image-down, matching an identity camera looking +Z."""
    eye = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye
    forward = forward / np.linalg.norm(forward)
    down = np.array([0.0, 1.0, 0.0])
    right = np.cross(down, forward)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    down_axis = np.cross(forward, right)
    rotation = np.stack([right, down_axis, forward], axis=0)
    translation = -rotation @ eye
    return rotation, translation


def render_box(
    k_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    textures: list[np.ndarray],
    bmin: np.ndarray,
    bmax: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Ray-cast an axis-aligned box. `textures` has one image per face, in order ±X ±Y ±Z."""
    inv_k = np.linalg.inv(k_matrix)
    center = camera_center(rotation, translation)
    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    pixels = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1)
    dirs_cam = pixels @ inv_k.T
    dirs = dirs_cam @ rotation
    bmin = np.asarray(bmin, dtype=np.float64)
    bmax = np.asarray(bmax, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (bmin - center) / dirs
        t1 = (bmax - center) / dirs
    t_near_axis = np.minimum(t0, t1)
    t_far_axis = np.maximum(t0, t1)
    t_near = np.max(t_near_axis, axis=-1)
    t_far = np.min(t_far_axis, axis=-1)
    hit = (t_far >= np.maximum(t_near, 0.0)) & np.isfinite(t_near)
    travel = np.where(t_near > 1e-6, t_near, t_far)
    point = center.reshape(1, 1, 3) + travel[:, :, None] * dirs
    # Which slab produced t_near.
    face_axis = np.argmax(t_near_axis, axis=-1)
    entering_min = t0[np.arange(height)[:, None], np.arange(width)[None, :], face_axis] <= t1[
        np.arange(height)[:, None], np.arange(width)[None, :], face_axis
    ]
    # Face index: axis 0..2, then +1 if we entered through bmax (the outward normal is +axis).
    # entering_min means the near plane is bmin, so the face is the negative side.
    face = face_axis * 2 + (~entering_min).astype(np.int32)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    span = np.maximum(bmax - bmin, 1e-8)
    # UV axes for each face: (u from, v from) coordinate indices.
    uv_axes = [(1, 2), (0, 2), (0, 1)]
    for face_id in range(6):
        mask = hit & (face == face_id)
        if not np.any(mask):
            continue
        axis = face_id // 2
        u_axis, v_axis = uv_axes[axis]
        u = (point[:, :, u_axis] - bmin[u_axis]) / span[u_axis]
        v = (point[:, :, v_axis] - bmin[v_axis]) / span[v_axis]
        texture = textures[face_id % len(textures)]
        tex_h, tex_w = texture.shape[:2]
        map_x = np.clip(u, 0, 1).astype(np.float32) * (tex_w - 1)
        map_y = (1.0 - np.clip(v, 0, 1)).astype(np.float32) * (tex_h - 1)
        sampled = cv2.remap(texture, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        image[mask] = sampled[mask]
    return image
