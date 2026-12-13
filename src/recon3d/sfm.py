"""Incremental SfM with known intrinsics.

The initial pair fixes the gauge: its first camera is the identity and the
baseline length is 1. Metric scale is recovered later by a similarity to a
reference, or it is already metric when poses are given.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from recon3d.geom import project_points, projection_matrix, rodrigues, rotation_angle_deg


def feature_norm(kind: str) -> int:
    if kind == "sift":
        return int(cv2.NORM_L2)
    if kind == "akaze":
        return int(cv2.NORM_HAMMING)
    raise ValueError(f"unknown feature {kind}")


def detect_features(
    images: list[np.ndarray], kind: str, max_keypoints: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    keypoints: list[np.ndarray] = []
    descriptors: list[np.ndarray] = []
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if kind == "sift":
            extractor = cv2.SIFT_create(nfeatures=max_keypoints)
        elif kind == "akaze":
            extractor = cv2.AKAZE_create()
        else:
            raise ValueError(f"unknown feature {kind}")
        found, desc = extractor.detectAndCompute(gray, None)
        if desc is None or len(found) == 0:
            keypoints.append(np.zeros((0, 2), dtype=np.float64))
            descriptors.append(np.zeros((0, 1), dtype=np.float32))
            continue
        if len(found) > max_keypoints:
            order = np.argsort([-kp.response for kp in found])[:max_keypoints]
            found = [found[int(i)] for i in order]
            desc = desc[order]
        keypoints.append(np.array([kp.pt for kp in found], dtype=np.float64))
        descriptors.append(desc)
    return keypoints, descriptors


def neighbor_pairs(n_views: int, window: int = 3, exhaustive_until: int = 16) -> list[tuple[int, int]]:
    if n_views <= exhaustive_until:
        return [(i, j) for i in range(n_views) for j in range(i + 1, n_views)]
    pairs = []
    for i in range(n_views):
        for delta in range(1, window + 1):
            j = i + delta
            if j < n_views:
                pairs.append((i, j))
    return pairs


def match_pairs(
    descriptors: list[np.ndarray],
    pairs: list[tuple[int, int]],
    norm: int,
    ratio: float = 0.75,
) -> dict[tuple[int, int], np.ndarray]:
    """Ratio-test matches. Each value is an (M, 2) array of keypoint indices (i, j)."""
    matched: dict[tuple[int, int], np.ndarray] = {}
    for i, j in pairs:
        desc_i = descriptors[i]
        desc_j = descriptors[j]
        if len(desc_i) < 2 or len(desc_j) < 2:
            matched[(i, j)] = np.zeros((0, 2), dtype=np.int32)
            continue
        if norm == cv2.NORM_L2:
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
            raw = matcher.knnMatch(np.asarray(desc_i, dtype=np.float32), np.asarray(desc_j, dtype=np.float32), k=2)
        else:
            matcher = cv2.BFMatcher(norm)
            raw = matcher.knnMatch(desc_i, desc_j, k=2)
        kept = []
        for pair in raw:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < ratio * second.distance:
                kept.append((first.queryIdx, first.trainIdx))
        matched[(i, j)] = np.asarray(kept, dtype=np.int32).reshape(-1, 2)
    return matched


def verify_matches(
    keypoints: list[np.ndarray],
    k_matrices: list[np.ndarray],
    raw_matches: dict[tuple[int, int], np.ndarray],
    min_inliers: int = 20,
) -> dict[tuple[int, int], dict]:
    verified: dict[tuple[int, int], dict] = {}
    for (i, j), pairs in raw_matches.items():
        if len(pairs) < min_inliers:
            continue
        result = _essential_inliers(keypoints[i][pairs[:, 0]], keypoints[j][pairs[:, 1]], k_matrices[i], k_matrices[j])
        if result is None:
            continue
        inlier_mask, rotation, translation, parallax = result
        count = int(inlier_mask.sum())
        if count < min_inliers:
            continue
        verified[(i, j)] = {
            "pairs": pairs[inlier_mask],
            "R": rotation,
            "t": translation,
            "parallax_px": parallax,
            "n_inliers": count,
        }
    return verified


def reconstruct(
    keypoints: list[np.ndarray],
    k_matrices: list[np.ndarray],
    verified: dict[tuple[int, int], dict],
    min_correspondences: int = 12,
) -> dict:
    started = time.perf_counter()
    n_views = len(keypoints)
    if not verified:
        return _empty(n_views, started)
    ranked = _rank_initial_pairs(verified)
    if not ranked:
        return _empty(n_views, started)
    rotations = [None] * n_views
    translations = [None] * n_views
    points = []
    observations = []
    kp_to_point = []
    i0, i1 = ranked[0]
    for i0, i1 in ranked:
        relative = verified[(i0, i1)]
        rotations = [None] * n_views
        translations = [None] * n_views
        rotations[i0] = np.eye(3)
        translations[i0] = np.zeros(3)
        baseline = float(np.linalg.norm(relative["t"]))
        rotations[i1] = relative["R"]
        translations[i1] = relative["t"] / max(baseline, 1e-8)
        points = []
        observations = []
        kp_to_point = [np.full(len(keypoints[v]), -1, dtype=np.int32) for v in range(n_views)]
        _triangulate_pair(
            i0,
            i1,
            relative["pairs"],
            rotations,
            translations,
            k_matrices,
            keypoints,
            points,
            observations,
            kp_to_point,
        )
        if len(points) >= 20:
            break
    if len(points) < 8:
        return _empty(n_views, started)
    registered = {i0, i1}
    skipped: set[int] = set()
    while len(registered) + len(skipped) < n_views:
        candidate = _next_view(registered, skipped, verified, kp_to_point, keypoints, points, min_correspondences)
        if candidate is None:
            break
        view, object_pts, image_pts, kp_ids = candidate
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            np.asarray(object_pts, dtype=np.float64).reshape(-1, 1, 3),
            np.asarray(image_pts, dtype=np.float64).reshape(-1, 1, 2),
            k_matrices[view],
            None,
            iterationsCount=200,
            reprojectionError=4.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 8:
            skipped.add(view)
            continue
        rotations[view] = rodrigues(rvec)
        translations[view] = np.asarray(tvec, dtype=np.float64).reshape(3)
        registered.add(view)
        trusted = {int(kp_ids[int(index)]) for index in inliers.ravel()}
        for other in list(registered):
            if other == view or rotations[other] is None:
                continue
            pairs = _pairs_between(view, other, verified)
            if pairs is None:
                continue
            _absorb_pair(
                view,
                other,
                pairs,
                rotations,
                translations,
                k_matrices,
                keypoints,
                points,
                observations,
                kp_to_point,
                trusted,
            )
    _refine_poses(i0, rotations, translations, k_matrices, keypoints, points, observations, registered)
    _retriangulate(rotations, translations, k_matrices, keypoints, points, observations)
    reproj = _reprojection_stats(points, observations, rotations, translations, k_matrices, keypoints)
    pose_r: list[np.ndarray | None] = []
    pose_t: list[np.ndarray | None] = []
    flags = []
    for view in range(n_views):
        if view in registered and rotations[view] is not None:
            pose_r.append(rotations[view])
            pose_t.append(translations[view])
            flags.append(True)
        else:
            pose_r.append(None)
            pose_t.append(None)
            flags.append(False)
    xyz = np.asarray(points, dtype=np.float64).reshape(-1, 3) if points else np.zeros((0, 3), dtype=np.float64)
    return {
        "R": pose_r,
        "t": pose_t,
        "registered": flags,
        "points": xyz,
        "observations": observations,
        "reproj_median_px": reproj["median"],
        "reproj_mean_px": reproj["mean"],
        "n_registered": int(sum(flags)),
        "n_points": int(len(xyz)),
        "init_pair": [int(i0), int(i1)],
        "seconds": time.perf_counter() - started,
    }


def triangulate_known_poses(
    keypoints: list[np.ndarray],
    k_matrices: list[np.ndarray],
    rotations: list[np.ndarray],
    translations: list[np.ndarray],
    verified: dict[tuple[int, int], dict],
) -> np.ndarray:
    """Sparse points from fixed metric poses and verified matches."""
    points: list[np.ndarray] = []
    observations: list[list[tuple[int, int]]] = []
    kp_to_point = [np.full(len(keypoints[v]), -1, dtype=np.int32) for v in range(len(keypoints))]
    pose_r: list[np.ndarray | None] = list(rotations)
    pose_t: list[np.ndarray | None] = list(translations)
    for (i, j), payload in verified.items():
        _triangulate_pair(
            i, j, payload["pairs"], pose_r, pose_t, k_matrices, keypoints, points, observations, kp_to_point
        )
    if not points:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(points, dtype=np.float64)


def _essential_inliers(pts_i: np.ndarray, pts_j: np.ndarray, k_i: np.ndarray, k_j: np.ndarray):
    pts_i_n = cv2.undistortPoints(pts_i.reshape(-1, 1, 2).astype(np.float64), k_i, None).reshape(-1, 2)
    pts_j_n = cv2.undistortPoints(pts_j.reshape(-1, 1, 2).astype(np.float64), k_j, None).reshape(-1, 2)
    fx = float((k_i[0, 0] + k_j[0, 0]) * 0.5)
    threshold = 1.5 / max(fx, 1.0)
    eye = np.eye(3, dtype=np.float64)
    essential, mask = cv2.findEssentialMat(pts_i_n, pts_j_n, eye, cv2.RANSAC, 0.999, threshold)
    if essential is None or mask is None:
        return None
    if essential.shape != (3, 3):
        essential = essential[:3]
    count, rotation, translation, pose_mask = cv2.recoverPose(essential, pts_i_n, pts_j_n, eye, mask=mask)
    if count < 12 or pose_mask is None:
        return None
    inliers = pose_mask.ravel().astype(bool)
    if int(inliers.sum()) < 12:
        return None
    parallax = float(np.median(np.linalg.norm(pts_i[inliers] - pts_j[inliers], axis=1)))
    return inliers, rotation, translation.reshape(3), parallax


def _rank_initial_pairs(verified: dict[tuple[int, int], dict]) -> list[tuple[int, int]]:
    ranked = []
    for key, payload in verified.items():
        angle = rotation_angle_deg(payload["R"])
        if angle > 80.0 or payload["parallax_px"] < 4.0:
            continue
        ranked.append((payload["n_inliers"], payload["parallax_px"], key))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked]


def _pairs_between(a: int, b: int, verified: dict[tuple[int, int], dict]) -> np.ndarray | None:
    if (a, b) in verified:
        return verified[(a, b)]["pairs"]
    if (b, a) in verified:
        swapped = verified[(b, a)]["pairs"]
        return np.stack([swapped[:, 1], swapped[:, 0]], axis=1)
    return None


def _triangulate_pair(i, j, pairs, rotations, translations, k_matrices, keypoints, points, observations, kp_to_point):
    if len(pairs) == 0 or rotations[i] is None or rotations[j] is None:
        return
    fresh = []
    for kp_i, kp_j in pairs:
        kp_i = int(kp_i)
        kp_j = int(kp_j)
        if kp_to_point[i][kp_i] >= 0 or kp_to_point[j][kp_j] >= 0:
            continue
        fresh.append((kp_i, kp_j))
    if len(fresh) < 6:
        return
    pts_i = np.array([keypoints[i][a] for a, _b in fresh], dtype=np.float64)
    pts_j = np.array([keypoints[j][b] for _a, b in fresh], dtype=np.float64)
    p_i = projection_matrix(k_matrices[i], rotations[i], translations[i])
    p_j = projection_matrix(k_matrices[j], rotations[j], translations[j])
    hom = cv2.triangulatePoints(p_i, p_j, pts_i.T, pts_j.T)
    # The homogeneous scale may be negative. Clipping it up to +epsilon
    # throws those points to infinity, so only replace a true zero.
    scale = hom[3:4].copy()
    scale[np.abs(scale) < 1e-12] = 1e-12
    xyz = (hom[:3] / scale).T
    for index, (kp_i, kp_j) in enumerate(fresh):
        point = xyz[index]
        if not np.isfinite(point).all():
            continue
        if (rotations[i] @ point + translations[i])[2] <= 0:
            continue
        if (rotations[j] @ point + translations[j])[2] <= 0:
            continue
        uv_i, _ = project_points(point, rotations[i], translations[i], k_matrices[i])
        uv_j, _ = project_points(point, rotations[j], translations[j], k_matrices[j])
        if np.linalg.norm(uv_i[0] - pts_i[index]) > 4.0 or np.linalg.norm(uv_j[0] - pts_j[index]) > 4.0:
            continue
        pid = len(points)
        points.append(point.astype(np.float64))
        observations.append([(i, kp_i), (j, kp_j)])
        kp_to_point[i][kp_i] = pid
        kp_to_point[j][kp_j] = pid
        if pid >= 10000:
            return


def _next_view(registered, skipped, verified, kp_to_point, keypoints, points, minimum):
    candidates: set[int] = set()
    for i, j in verified:
        if i in registered and j not in registered and j not in skipped:
            candidates.add(j)
        elif j in registered and i not in registered and i not in skipped:
            candidates.add(i)
    best = None
    best_count = minimum - 1
    for view in candidates:
        pids: list[int] = []
        image_pts: list[np.ndarray] = []
        kp_ids: list[int] = []
        seen: set[int] = set()
        for other in registered:
            pairs = _pairs_between(view, other, verified)
            if pairs is None:
                continue
            for kp_view, kp_other in pairs:
                kp_view = int(kp_view)
                if kp_view in seen:
                    continue
                pid = int(kp_to_point[other][int(kp_other)])
                if pid < 0:
                    continue
                seen.add(kp_view)
                pids.append(pid)
                image_pts.append(keypoints[view][kp_view])
                kp_ids.append(kp_view)
        if len(pids) > best_count:
            best_count = len(pids)
            best = (
                view,
                np.array([points[pid] for pid in pids], dtype=np.float64),
                np.array(image_pts, dtype=np.float64),
                np.array(kp_ids, dtype=np.int32),
            )
    return best


def _absorb_pair(view, other, pairs, rotations, translations, k_matrices, keypoints, points, observations, kp_to_point, trusted):
    fresh = []
    for kp_view, kp_other in pairs:
        kp_view = int(kp_view)
        kp_other = int(kp_other)
        pid_other = int(kp_to_point[other][kp_other])
        pid_view = int(kp_to_point[view][kp_view])
        if pid_other >= 0 and pid_view < 0 and kp_view in trusted:
            pred, depth = project_points(points[pid_other], rotations[view], translations[view], k_matrices[view])
            if depth[0] > 0 and np.linalg.norm(pred[0] - keypoints[view][kp_view]) < 4.0:
                kp_to_point[view][kp_view] = pid_other
                observations[pid_other].append((view, kp_view))
        elif pid_other < 0 and pid_view < 0:
            fresh.append((kp_view, kp_other))
    if len(fresh) >= 6:
        _triangulate_pair(
            view,
            other,
            np.array(fresh, dtype=np.int32),
            rotations,
            translations,
            k_matrices,
            keypoints,
            points,
            observations,
            kp_to_point,
        )


def _refine_poses(anchor, rotations, translations, k_matrices, keypoints, points, observations, registered):
    """Two rounds of resection with the anchor camera held fixed, then the caller retriangulates."""
    if not points:
        return
    for _round in range(2):
        _retriangulate(rotations, translations, k_matrices, keypoints, points, observations)
        for view in list(registered):
            if view == anchor or rotations[view] is None:
                continue
            obj = []
            img = []
            for pid, obs in enumerate(observations):
                for seen_view, kp in obs:
                    if seen_view != view:
                        continue
                    obj.append(points[pid])
                    img.append(keypoints[view][kp])
            if len(obj) < 8:
                continue
            guess_r, _ = cv2.Rodrigues(rotations[view])
            ok, rvec, tvec = cv2.solvePnP(
                np.asarray(obj, dtype=np.float64).reshape(-1, 1, 3),
                np.asarray(img, dtype=np.float64).reshape(-1, 1, 2),
                k_matrices[view],
                None,
                guess_r,
                translations[view].reshape(3, 1),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok:
                rotations[view] = rodrigues(rvec)
                translations[view] = np.asarray(tvec, dtype=np.float64).reshape(3)


def _retriangulate(rotations, translations, k_matrices, keypoints, points, observations):
    for pid, obs in enumerate(observations):
        rows = []
        for view, kp in obs:
            if rotations[view] is None:
                continue
            p_mat = projection_matrix(k_matrices[view], rotations[view], translations[view])
            u_coord, v_coord = keypoints[view][kp]
            rows.append(u_coord * p_mat[2] - p_mat[0])
            rows.append(v_coord * p_mat[2] - p_mat[1])
        if len(rows) < 4:
            continue
        _u, _s, vt = np.linalg.svd(np.stack(rows, axis=0))
        hom = vt[-1]
        if abs(float(hom[3])) < 1e-12:
            continue
        point = hom[:3] / hom[3]
        if np.isfinite(point).all():
            points[pid] = point.astype(np.float64)


def _reprojection_stats(points, observations, rotations, translations, k_matrices, keypoints):
    errors = []
    for pid, obs in enumerate(observations):
        for view, kp in obs:
            if rotations[view] is None:
                continue
            pred, depth = project_points(points[pid], rotations[view], translations[view], k_matrices[view])
            if depth[0] <= 0:
                errors.append(50.0)
                continue
            errors.append(float(np.linalg.norm(pred[0] - keypoints[view][kp])))
    if not errors:
        return {"median": None, "mean": None}
    arr = np.asarray(errors, dtype=np.float64)
    return {"median": float(np.median(arr)), "mean": float(np.mean(arr))}


def _empty(n_views: int, started: float) -> dict:
    return {
        "R": [None] * n_views,
        "t": [None] * n_views,
        "registered": [False] * n_views,
        "points": np.zeros((0, 3), dtype=np.float64),
        "observations": [],
        "reproj_median_px": None,
        "reproj_mean_px": None,
        "n_registered": 0,
        "n_points": 0,
        "init_pair": None,
        "seconds": time.perf_counter() - started,
    }
