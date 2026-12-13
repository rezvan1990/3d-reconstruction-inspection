"""Signed distance from a scan to a reference, and connected out-of-tolerance regions."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from recon3d.geom import apply_rigid


def signed_deviation(
    scan: np.ndarray,
    reference: np.ndarray,
    reference_normals: np.ndarray,
) -> np.ndarray:
    """Signed distance (scan minus reference) along the reference normal.

    Positive means the scan point lies on the normal's side of the reference point.
    """
    tree = cKDTree(reference)
    _dist, index = tree.query(scan)
    delta = scan - reference[index]
    return np.sum(delta * reference_normals[index], axis=1)


def reference_gaps(reference: np.ndarray, scan: np.ndarray) -> np.ndarray:
    """Distance from each reference point to the nearest scan point. Large means missing material."""
    if len(scan) == 0:
        return np.full(len(reference), np.inf)
    tree = cKDTree(scan)
    distances, _idx = tree.query(reference)
    return np.asarray(distances, dtype=np.float64)


def cluster_mask(points: np.ndarray, mask: np.ndarray, voxel: float, min_points: int) -> list[np.ndarray]:
    """Connected components of the True points, 26-connectivity on a voxel grid."""
    chosen = points[mask]
    if len(chosen) == 0:
        return []
    keys = np.floor(chosen / voxel).astype(np.int64)
    occupied: dict[tuple[int, int, int], int] = {}
    for index, key in enumerate(keys):
        occupied.setdefault(tuple(int(v) for v in key), index)
    seen: set[tuple[int, int, int]] = set()
    components: list[list[int]] = []
    offsets = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for key in list(occupied):
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        members = []
        while stack:
            current = stack.pop()
            members.append(occupied[current])
            for offset in offsets:
                nxt = (current[0] + offset[0], current[1] + offset[1], current[2] + offset[2])
                if nxt in occupied and nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(members) >= min_points:
            components.append(members)
    return [chosen[np.array(members, dtype=int)] for members in components]


def deviation_report(
    scan: np.ndarray,
    reference: np.ndarray,
    reference_normals: np.ndarray,
    tolerance: float,
    *,
    cluster_voxel: float,
    min_cluster: int,
) -> dict:
    signed = signed_deviation(scan, reference, reference_normals)
    absolute = np.abs(signed)
    outliers = absolute > tolerance
    clusters = cluster_mask(scan, outliers, cluster_voxel, min_cluster)
    return {
        "signed": signed,
        "rmse": float(np.sqrt(np.mean(signed**2))) if len(signed) else None,
        "mean_abs": float(np.mean(absolute)) if len(signed) else None,
        "median_abs": float(np.median(absolute)) if len(signed) else None,
        "p95_abs": float(np.percentile(absolute, 95)) if len(signed) else None,
        "fraction_out": float(np.mean(outliers)) if len(signed) else None,
        "n_out": int(outliers.sum()),
        "n_points": int(len(signed)),
        "n_clusters": len(clusters),
        "clusters": clusters,
        "out_of_tolerance": bool(len(clusters) > 0),
    }


def apply_registration(scan: np.ndarray, registration: dict) -> np.ndarray:
    return apply_rigid(scan, registration["R"], registration["t"])
