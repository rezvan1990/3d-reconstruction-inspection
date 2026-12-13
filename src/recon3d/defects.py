"""A small asymmetric plate, and dents, bumps, and missing regions of known size.

Units are whatever the caller uses. The evaluation uses millimetres.
"""

from __future__ import annotations

import numpy as np


def plate_cloud(spacing: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """120 x 80 x 10 mm plate with a boss, so the shape is not symmetric.

    Returns points and a per-point face id (0 top, 1 bottom, 2..5 sides, 6 boss).
    """
    length, width, thick = 120.0, 80.0, 10.0
    points = []
    faces = []

    def add_grid(xs, ys, z, face):
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
        points.append(pts)
        faces.append(np.full(len(pts), face, dtype=np.int32))

    xs = np.arange(0.0, length + 1e-6, spacing)
    ys = np.arange(0.0, width + 1e-6, spacing)
    add_grid(xs, ys, thick, 0)
    add_grid(xs, ys, 0.0, 1)
    zs = np.arange(0.0, thick + 1e-6, spacing)
    # Sides.
    for x, face in ((0.0, 2), (length, 3)):
        gy, gz = np.meshgrid(ys, zs)
        pts = np.stack([np.full(gy.size, x), gy.ravel(), gz.ravel()], axis=1)
        points.append(pts)
        faces.append(np.full(len(pts), face, dtype=np.int32))
    for y, face in ((0.0, 4), (width, 5)):
        gx, gz = np.meshgrid(xs, zs)
        pts = np.stack([gx.ravel(), np.full(gx.size, y), gz.ravel()], axis=1)
        points.append(pts)
        faces.append(np.full(len(pts), face, dtype=np.int32))
    # Boss on the top face, centered near (36, 28), radius 8, height 6.
    boss_c = np.array([36.0, 28.0])
    boss_r = 8.0
    boss_h = 6.0
    bx = np.arange(boss_c[0] - boss_r, boss_c[0] + boss_r + 1e-6, spacing)
    by = np.arange(boss_c[1] - boss_r, boss_c[1] + boss_r + 1e-6, spacing)
    gx, gy = np.meshgrid(bx, by)
    inside = (gx - boss_c[0]) ** 2 + (gy - boss_c[1]) ** 2 <= boss_r**2
    top = np.stack([gx[inside], gy[inside], np.full(int(inside.sum()), thick + boss_h)], axis=1)
    points.append(top)
    faces.append(np.full(len(top), 6, dtype=np.int32))
    # Boss wall.
    angles = np.linspace(0, 2 * np.pi, int(2 * np.pi * boss_r / spacing), endpoint=False)
    for z in zs + thick:
        if z > thick + boss_h:
            continue
        wall = np.stack(
            [boss_c[0] + boss_r * np.cos(angles), boss_c[1] + boss_r * np.sin(angles), np.full(len(angles), z)],
            axis=1,
        )
        points.append(wall)
        faces.append(np.full(len(wall), 6, dtype=np.int32))
    cloud = np.concatenate(points, axis=0)
    face_ids = np.concatenate(faces, axis=0)
    return cloud, face_ids


def apply_defect(
    points: np.ndarray,
    kind: str,
    center_xy: np.ndarray,
    radius: float,
    depth: float,
    surface_z: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the modified cloud and a boolean mask of points the defect changed.

    dent and bump move top-face points. missing deletes them.
    `depth` is the peak displacement for a dent or a bump. `radius` is the footprint.
    """
    points = np.asarray(points, dtype=np.float64).copy()
    xy = points[:, :2]
    dist = np.linalg.norm(xy - np.asarray(center_xy, dtype=np.float64).reshape(1, 2), axis=1)
    on_top = np.abs(points[:, 2] - surface_z) <= 1.0
    region = on_top & (dist <= radius)
    if kind == "missing":
        keep = ~region
        return points[keep], region
    if kind not in {"dent", "bump"}:
        raise ValueError(kind)
    if not np.any(region):
        return points, region
    # Cosine lobe: peak `depth` at the center, zero at the radius.
    lobe = 0.5 * (1.0 + np.cos(np.pi * np.clip(dist[region] / radius, 0.0, 1.0)))
    sign = -1.0 if kind == "dent" else 1.0
    points[region, 2] = points[region, 2] + sign * depth * lobe
    return points, region
