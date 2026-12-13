"""Accuracy, completeness, Chamfer distance, and F-score.

Both clouds are voxel-averaged first so the sampling density does not decide
the score. Distances are nearest-neighbor distances in the same unit as the
points.

accuracy = mean distance from reconstruction points to the reference
completeness = mean distance from reference points to the reconstruction
chamfer = 0.5 * (accuracy + completeness)

Precision is the fraction of reconstruction points within tau of the reference.
Recall is the fraction of reference points within tau of the reconstruction.
F-score is their harmonic mean. tau is in the same unit as the points.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from recon3d.geom import voxel_downsample


def cloud_metrics(
    reconstruction: np.ndarray,
    reference: np.ndarray,
    taus: list[float],
    voxel: float,
) -> dict:
    recon, _c, _e = voxel_downsample(reconstruction, voxel)
    ref, _c2, _e2 = voxel_downsample(reference, voxel)
    if len(recon) == 0 or len(ref) == 0:
        return {
            "n_recon": int(len(recon)),
            "n_reference": int(len(ref)),
            "voxel": voxel,
            "accuracy": None,
            "completeness": None,
            "chamfer": None,
            "accuracy_median": None,
            "completeness_median": None,
            "fscore": {str(tau): None for tau in taus},
        }
    acc = _directed(recon, ref)
    comp = _directed(ref, recon)
    fscores = {}
    for tau in taus:
        precision = float(np.mean(acc <= tau))
        recall = float(np.mean(comp <= tau))
        if precision + recall == 0:
            score = 0.0
        else:
            score = 2.0 * precision * recall / (precision + recall)
        fscores[str(tau)] = {
            "precision": precision,
            "recall": recall,
            "fscore": float(score),
        }
    return {
        "n_recon": int(len(recon)),
        "n_reference": int(len(ref)),
        "voxel": voxel,
        "accuracy": float(np.mean(acc)),
        "completeness": float(np.mean(comp)),
        "chamfer": float(0.5 * (np.mean(acc) + np.mean(comp))),
        "accuracy_median": float(np.median(acc)),
        "completeness_median": float(np.median(comp)),
        "accuracy_p90": float(np.percentile(acc, 90)),
        "completeness_p90": float(np.percentile(comp, 90)),
        "fscore": fscores,
    }


def _directed(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    tree = cKDTree(target)
    distances, _idx = tree.query(source, workers=-1)
    return np.asarray(distances, dtype=np.float64)
