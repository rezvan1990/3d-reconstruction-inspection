"""Plane-sweep multi-view stereo.

A fronto-parallel plane in the reference camera is warped into each neighbor
with the plane-induced homography (Collins, 1996). The winning depth is the
one with the highest zero-mean normalized cross correlation, kept only when it
reprojects consistently into a neighbor.
"""

from __future__ import annotations

import cv2
import numpy as np

from recon3d.geom import camera_center, optical_axis, voxel_downsample


def select_neighbors(
    rotations: list[np.ndarray | None],
    translations: list[np.ndarray | None],
    k: int = 3,
    max_angle_deg: float = 40.0,
) -> list[list[int]]:
    centers = []
    axes = []
    valid = []
    for rotation, translation in zip(rotations, translations, strict=True):
        if rotation is None or translation is None:
            centers.append(np.zeros(3))
            axes.append(np.array([0.0, 0.0, 1.0]))
            valid.append(False)
        else:
            centers.append(camera_center(rotation, translation))
            axes.append(optical_axis(rotation))
            valid.append(True)
    centers_arr = np.stack(centers)
    axes_arr = np.stack(axes)
    chosen: list[list[int]] = []
    for i in range(len(rotations)):
        if not valid[i]:
            chosen.append([])
            continue
        distance = np.linalg.norm(centers_arr - centers_arr[i], axis=1)
        cosine = np.clip(axes_arr @ axes_arr[i], -1.0, 1.0)
        angle = np.degrees(np.arccos(cosine))
        order = np.argsort(distance)
        picked = _pick(order, distance, angle, valid, i, k, max_angle_deg)
        if len(picked) < 2:
            picked = _pick(order, distance, angle, valid, i, k, max_angle_deg * 1.8)
        chosen.append(picked)
    return chosen


def depth_range(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> tuple[float, float] | None:
    if len(points) < 8:
        return None
    z_values = (rotation @ points.T)[2] + float(np.asarray(translation).reshape(3)[2])
    z_values = z_values[np.isfinite(z_values) & (z_values > 1e-4)]
    if len(z_values) < 8:
        return None
    near = float(np.percentile(z_values, 10) * 0.85)
    far = float(np.percentile(z_values, 90) * 1.15)
    near = max(near, 1e-4)
    if far <= near * 1.15:
        far = near * 4.0
    return near, far


def plane_count(near: float, far: float, focal: float, baseline: float, pixel: float = 1.0, cap: int = 48) -> int:
    """Enough inverse-depth steps for about `pixel` of disparity at this baseline."""
    step = pixel / max(focal * max(baseline, 1e-4), 1e-6)
    span = abs(1.0 / near - 1.0 / far)
    count = int(np.ceil(span / max(step, 1e-6)))
    return int(np.clip(count, 16, cap))


def plane_sweep(
    images: list[np.ndarray],
    rotations: list[np.ndarray | None],
    translations: list[np.ndarray | None],
    k_matrices: list[np.ndarray],
    sparse_points: np.ndarray,
    n_depths: int = 48,
    n_neighbors: int = 3,
    window: int = 5,
    min_ncc: float = 0.25,
    unique_margin: float = 0.02,
    pixel_thresh: float = 2.0,
    stride: int = 2,
    voxel: float = 0.01,
) -> dict:
    grays = []
    for image in images:
        if image.ndim == 3:
            grays.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32))
        else:
            grays.append(image.astype(np.float32))
    neighbors = select_neighbors(rotations, translations, k=n_neighbors)
    depth_maps: list[np.ndarray] = []
    for index, gray in enumerate(grays):
        if rotations[index] is None or len(neighbors[index]) == 0:
            depth_maps.append(np.full(gray.shape, np.nan, dtype=np.float32))
            continue
        span = depth_range(sparse_points, rotations[index], translations[index])
        if span is None:
            depth_maps.append(np.full(gray.shape, np.nan, dtype=np.float32))
            continue
        baseline = _median_baseline(index, neighbors[index], rotations, translations)
        depths_here = plane_count(span[0], span[1], float(k_matrices[index][0, 0]), baseline, cap=n_depths)
        depth_maps.append(
            _sweep_one(
                index,
                grays,
                rotations,
                translations,
                k_matrices,
                neighbors[index],
                span,
                depths_here,
                window,
                min_ncc,
                unique_margin,
            )
        )
    _enforce_consistency(depth_maps, rotations, translations, k_matrices, neighbors, pixel_thresh)
    points, colors = _backproject(images, depth_maps, rotations, translations, k_matrices, stride)
    if len(points) == 0:
        return {
            "points": points,
            "colors": colors,
            "depth_maps": depth_maps,
            "n_points_raw": 0,
            "n_points": 0,
        }
    fused, fused_colors, _extra = voxel_downsample(points, voxel, colors)
    return {
        "points": fused,
        "colors": fused_colors if fused_colors is not None else np.full((len(fused), 3), 180, dtype=np.uint8),
        "depth_maps": depth_maps,
        "n_points_raw": int(len(points)),
        "n_points": int(len(fused)),
    }


def plane_homography(
    r_ref: np.ndarray,
    t_ref: np.ndarray,
    k_ref: np.ndarray,
    r_nbr: np.ndarray,
    t_nbr: np.ndarray,
    k_nbr: np.ndarray,
    depth: float,
) -> np.ndarray:
    """Map a reference pixel on the plane Z=depth to the neighbor image."""
    r_rel = r_nbr @ r_ref.T
    t_rel = np.asarray(t_nbr, dtype=np.float64).reshape(3) - r_rel @ np.asarray(t_ref, dtype=np.float64).reshape(3)
    normal = np.array([0.0, 0.0, 1.0])
    # X_nbr = R_rel X_ref + t_rel, and the plane is Z = depth in the reference camera.
    return k_nbr @ (r_rel + np.outer(t_rel, normal) / depth) @ np.linalg.inv(k_ref)


def _median_baseline(index, neighbor_ids, rotations, translations) -> float:
    center = camera_center(rotations[index], translations[index])
    distances = [np.linalg.norm(camera_center(rotations[j], translations[j]) - center) for j in neighbor_ids]
    return float(np.median(distances)) if distances else 0.1


def _pick(order, distance, angle, valid, i, k, max_angle) -> list[int]:
    picked = []
    for j in order:
        j = int(j)
        if j == i or not valid[j]:
            continue
        if distance[j] <= 1e-8:
            continue
        if angle[j] > max_angle:
            continue
        picked.append(j)
        if len(picked) == k:
            break
    return picked


def _sweep_one(index, grays, rotations, translations, k_matrices, neighbor_ids, span, n_depths, window, min_ncc, unique_margin):
    ref = grays[index]
    height, width = ref.shape
    near, far = span
    inv = np.linspace(1.0 / far, 1.0 / near, n_depths)
    depths = 1.0 / inv
    ref_mean = cv2.boxFilter(ref, -1, (window, window))
    ref_sq = cv2.boxFilter(ref * ref, -1, (window, window))
    volume = np.full((n_depths, height, width), 2.0, dtype=np.float32)
    for di, depth in enumerate(depths):
        acc = np.zeros((height, width), dtype=np.float32)
        cnt = np.zeros((height, width), dtype=np.float32)
        for nbr in neighbor_ids:
            homography = plane_homography(
                rotations[index],
                translations[index],
                k_matrices[index],
                rotations[nbr],
                translations[nbr],
                k_matrices[nbr],
                float(depth),
            )
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            warped = cv2.warpPerspective(grays[nbr], homography, (width, height), flags=flags, borderValue=0)
            mask = cv2.warpPerspective(
                np.ones_like(grays[nbr]), homography, (width, height), flags=flags, borderValue=0
            )
            valid = mask > 0.95
            if int(valid.sum()) < 32:
                continue
            cost = _zncc_cost(ref, ref_mean, ref_sq, warped, window)
            acc += np.where(valid, cost, 0.0)
            cnt += valid.astype(np.float32)
        good = cnt > 0
        volume[di][good] = acc[good] / cnt[good]
    best_index = np.argmin(volume, axis=0)
    best_cost = np.take_along_axis(volume, best_index[None], axis=0)[0]
    second = np.partition(volume, 1, axis=0)[1]
    delta = _parabolic_delta(volume, best_index)
    step = float(inv[1] - inv[0]) if n_depths > 1 else 0.0
    inv_map = inv[best_index] + delta * step
    depth_map = np.full((height, width), np.nan, dtype=np.float32)
    # A unique minimum: the runner-up has to be clearly worse. This drops
    # textureless pixels whose cost is flat across depth.
    keep = best_cost < (1.0 - min_ncc)
    if unique_margin > 0:
        keep &= second > best_cost + unique_margin
    depth_map[keep] = (1.0 / np.maximum(inv_map[keep], 1e-6)).astype(np.float32)
    return depth_map


def _zncc_cost(ref, ref_mean, ref_sq, warped, window):
    kernel = (window, window)
    war_mean = cv2.boxFilter(warped, -1, kernel)
    war_sq = cv2.boxFilter(warped * warped, -1, kernel)
    cross = cv2.boxFilter(ref * warped, -1, kernel)
    ref_var = np.maximum(ref_sq - ref_mean * ref_mean, 1e-4)
    war_var = np.maximum(war_sq - war_mean * war_mean, 0.0)
    ncc = (cross - ref_mean * war_mean) / np.sqrt(ref_var * np.maximum(war_var, 1e-4))
    return 1.0 - np.clip(ncc, -1.0, 1.0)


def _parabolic_delta(volume: np.ndarray, best_index: np.ndarray) -> np.ndarray:
    n_depths = volume.shape[0]
    left = np.clip(best_index - 1, 0, n_depths - 1)
    right = np.clip(best_index + 1, 0, n_depths - 1)
    c0 = np.take_along_axis(volume, left[None], axis=0)[0]
    c1 = np.take_along_axis(volume, best_index[None], axis=0)[0]
    c2 = np.take_along_axis(volume, right[None], axis=0)[0]
    denom = c0 + c2 - 2.0 * c1
    delta = np.zeros_like(c1)
    usable = np.abs(denom) > 1e-6
    interior = (best_index > 0) & (best_index < n_depths - 1)
    mask = usable & interior
    delta[mask] = 0.5 * (c0[mask] - c2[mask]) / denom[mask]
    return np.clip(delta, -0.5, 0.5)


def _enforce_consistency(depth_maps, rotations, translations, k_matrices, neighbors, pixel_thresh):
    for i, depth in enumerate(depth_maps):
        if not neighbors[i] or rotations[i] is None:
            continue
        j = neighbors[i][0]
        if rotations[j] is None or not np.isfinite(depth_maps[j]).any():
            continue
        valid = np.isfinite(depth)
        ys, xs = np.where(valid)
        if len(xs) == 0:
            continue
        world = _unproject(xs, ys, depth[ys, xs], k_matrices[i], rotations[i], translations[i])
        pixels_j, z_j = _project_indexed(world, rotations[j], translations[j], k_matrices[j])
        height, width = depth_maps[j].shape
        inside = (
            (z_j > 0)
            & (pixels_j[:, 0] >= 0)
            & (pixels_j[:, 0] < width - 1)
            & (pixels_j[:, 1] >= 0)
            & (pixels_j[:, 1] < height - 1)
        )
        sampled = np.zeros(len(xs), dtype=np.float32)
        if int(inside.sum()) > 0:
            nbr = np.nan_to_num(depth_maps[j], nan=0.0).astype(np.float32)
            sampled[inside] = _remap_samples(nbr, pixels_j[inside, 0], pixels_j[inside, 1])
        agree = np.zeros(len(xs), dtype=bool)
        use = inside & (sampled > 0)
        if int(use.sum()) > 0:
            back = _unproject(
                pixels_j[use, 0],
                pixels_j[use, 1],
                sampled[use],
                k_matrices[j],
                rotations[j],
                translations[j],
            )
            back_pix, back_z = _project_indexed(back, rotations[i], translations[i], k_matrices[i])
            err = np.linalg.norm(back_pix - np.stack([xs[use], ys[use]], axis=1), axis=1)
            agree[use] = (back_z > 0) & (err < pixel_thresh)
        drop_y = ys[~agree]
        drop_x = xs[~agree]
        depth[drop_y, drop_x] = np.nan


def geometric_support(
    depth_maps: list[np.ndarray],
    rotations: list[np.ndarray | None],
    translations: list[np.ndarray | None],
    k_matrices: list[np.ndarray],
    neighbors: list[list[int]],
    pixel_thresh: float = 2.0,
    rel_thresh: float = 0.02,
) -> list[np.ndarray]:
    """How many neighbors reproject each depth pixel within the thresholds.

    A neighbor agrees when the back-projected pixel error is below pixel_thresh
    and the relative depth error is below rel_thresh. Support is zero where
    the depth is missing.
    """
    support: list[np.ndarray] = []
    for index, depth in enumerate(depth_maps):
        counts = np.zeros(depth.shape, dtype=np.int16)
        if rotations[index] is None or not neighbors[index]:
            support.append(counts)
            continue
        valid = np.isfinite(depth)
        ys, xs = np.where(valid)
        if len(xs) == 0:
            support.append(counts)
            continue
        world = _unproject(xs, ys, depth[ys, xs], k_matrices[index], rotations[index], translations[index])
        agree = np.zeros(len(xs), dtype=np.int16)
        for nbr in neighbors[index][:4]:
            if rotations[nbr] is None or not np.isfinite(depth_maps[nbr]).any():
                continue
            pixels, z_expected = _project_indexed(world, rotations[nbr], translations[nbr], k_matrices[nbr])
            height, width = depth_maps[nbr].shape
            inside = (
                (z_expected > 0)
                & (pixels[:, 0] >= 0)
                & (pixels[:, 0] < width - 1)
                & (pixels[:, 1] >= 0)
                & (pixels[:, 1] < height - 1)
            )
            sampled = np.zeros(len(xs), dtype=np.float32)
            if int(inside.sum()) > 0:
                nbr_depth = np.nan_to_num(depth_maps[nbr], nan=0.0).astype(np.float32)
                sampled[inside] = _remap_samples(nbr_depth, pixels[inside, 0], pixels[inside, 1])
            use = inside & (sampled > 0)
            if int(use.sum()) == 0:
                continue
            back = _unproject(
                pixels[use, 0],
                pixels[use, 1],
                sampled[use],
                k_matrices[nbr],
                rotations[nbr],
                translations[nbr],
            )
            back_pix, back_z = _project_indexed(back, rotations[index], translations[index], k_matrices[index])
            err = np.linalg.norm(back_pix - np.stack([xs[use], ys[use]], axis=1), axis=1)
            relative = np.abs(z_expected[use] - sampled[use]) / np.maximum(z_expected[use], 1e-6)
            good = np.zeros(len(xs), dtype=bool)
            good[use] = (back_z > 0) & (err < pixel_thresh) & (relative < rel_thresh)
            agree += good.astype(np.int16)
        counts[ys, xs] = agree
        support.append(counts)
    return support


def _remap_samples(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """cv2.remap refuses maps wider than 32767, so sample in chunks."""
    xs = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(ys, dtype=np.float32)
    out = np.empty(len(xs), dtype=np.float32)
    chunk = 20000
    for start in range(0, len(xs), chunk):
        stop = min(start + chunk, len(xs))
        sampled = cv2.remap(
            image,
            xs[start:stop].reshape(1, -1),
            ys[start:stop].reshape(1, -1),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        out[start:stop] = sampled.ravel()
    return out


def _unproject(xs, ys, z_values, k_matrix, rotation, translation):
    inv_k = np.linalg.inv(k_matrix)
    pixels = np.stack([np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), np.ones(len(xs))], axis=0)
    rays = inv_k @ pixels
    camera = rays * np.asarray(z_values, dtype=np.float64).reshape(1, -1)
    world = rotation.T @ (camera - np.asarray(translation, dtype=np.float64).reshape(3, 1))
    return world.T


def _project_indexed(world, rotation, translation, k_matrix):
    camera = (rotation @ world.T) + np.asarray(translation, dtype=np.float64).reshape(3, 1)
    depth = camera[2]
    homogeneous = k_matrix @ camera
    pixels = (homogeneous[:2] / np.clip(homogeneous[2:3], 1e-12, None)).T
    return pixels, depth


def _backproject(images, depth_maps, rotations, translations, k_matrices, stride):
    chunks = []
    colors = []
    for i, depth in enumerate(depth_maps):
        if rotations[i] is None:
            continue
        valid = np.isfinite(depth)
        if stride > 1:
            grid = np.zeros_like(valid)
            grid[::stride, ::stride] = True
            valid &= grid
        ys, xs = np.where(valid)
        if len(xs) == 0:
            continue
        world = _unproject(xs, ys, depth[ys, xs], k_matrices[i], rotations[i], translations[i])
        bgr = images[i]
        cols = bgr[ys, xs][:, ::-1].copy()  # RGB
        chunks.append(world)
        colors.append(cols)
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)
    return np.concatenate(chunks, axis=0), np.concatenate(colors, axis=0)
