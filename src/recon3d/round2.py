"""Calibrated-pose fusion round. Writes results/round2.json and refreshes assets/.

The main rows use the ETH3D poses. SfM is one pipes ablation. The plate trials
use the multi-hypothesis registration.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from recon3d.defects import apply_defect, plate_cloud
from recon3d.eth3d import (
    load_ground_truth,
    load_images,
    load_views,
    observed_surface,
    select_nested,
)
from recon3d.fusion import fuse_views, load_depth_anything
from recon3d.geom import apply_rigid, rotation_angle_deg, voxel_downsample
from recon3d.inspect import cluster_mask, reference_gaps
from recon3d.metrics import cloud_metrics
from recon3d.pipeline import run_reconstruction
from recon3d.plyio import write_ply
from recon3d.register import estimate_normals, global_register, orient_towards
from recon3d.render import (
    colorize_signed,
    line_chart,
    side_by_side,
    turntable_frames,
    write_gif,
    write_mp4,
)
from recon3d.seed import seed_everything

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "eth3d" / "raw"
RESULTS = REPO / "results"
ASSETS = REPO / "assets"
DEPTH_ANYTHING = REPO / "models" / "depth_anything_v2_small.onnx"
TAUS = [10, 20, 50, 100]


def main() -> None:
    seed_everything(0)
    previous = json.loads((RESULTS / "summary.json").read_text())
    old = _previous_pipes(previous)
    model = load_depth_anything(DEPTH_ANYTHING)
    rows = []
    previews = {}
    for scene, n_views, width, voxel in (
        ("pipes", 14, 640, 0.01),
        ("relief", 20, 640, 0.01),
    ):
        loaded, gt = _load(scene, n_views, width, voxel)
        print(f"scene {scene} views {len(loaded)} gt {len(gt)}", flush=True)
        surface = observed_surface(gt, loaded, long_edge=320)
        surface, _c, _e = voxel_downsample(surface, voxel)
        base = _baseline(loaded, surface, voxel)
        rows.append({"scene": scene, "method": "plane_sweep", "poses": "calibrated", **_public(base)})
        print(" baseline", _brief(base), flush=True)
        fused = _fused(loaded, surface, model, voxel)
        rows.append({"scene": scene, "method": "depth_anything_fill", "poses": "calibrated", **fused["row"]})
        print(" fused", _brief(fused["row"]), "holes", fused["row"].get("n_holes_kept"), flush=True)
        previews[scene] = {"loaded": loaded, "surface": surface, **fused["preview"]}
    sfm = _sfm_ablation()
    rows.append(sfm)
    print(" sfm ablation", _brief(sfm), flush=True)
    defects = _plate_study()
    print(" plate false alarms", defects["clean_false_alarms"], "seconds", defects["median_seconds"], flush=True)
    reg = _pipes_registration(previews["pipes"])
    print(" pipes registration deg", reg["recovered_rotation_error_deg"], "rmse_m", reg["rmse_m"], flush=True)
    hero = _choose_hero(rows)
    _write_assets(previews[hero["scene"]], hero, defects)
    payload = {
        "previous_pipes_calibrated_sweep": old,
        "rows": rows,
        "defects": defects,
        "pipes_registration": reg,
        "hero": hero,
        "seed": 0,
        "note": (
            "Main rows use ETH3D calibrated poses. "
            "DTU's 20 GB training archive was not downloaded; relief is the object-scale laser scene."
        ),
    }
    (RESULTS / "round2.json").write_text(json.dumps(payload), encoding="utf-8")
    print("wrote", RESULTS / "round2.json", flush=True)


def _load(scene: str, n_views: int, width: int, voxel: float):
    root = DATA / scene
    views = load_views(root)
    chosen = select_nested(views, [n_views])[min(n_views, len(views))]
    # select_nested keys the requested count, which is capped inside select_trajectory.
    if n_views not in select_nested(views, [n_views]):
        chosen = select_nested(views, [len(views)])[len(views)]
    loaded = load_images(chosen, width)
    gt = load_ground_truth(root, voxel)
    return loaded, gt


def _baseline(loaded, surface, voxel) -> dict:
    started = time.perf_counter()
    result = run_reconstruction(
        [view["image"] for view in loaded],
        [view["K"] for view in loaded],
        feature="sift",
        method="plane_sweep",
        gt_rotations=[view["R"] for view in loaded],
        gt_translations=[view["t"] for view in loaded],
        use_gt_poses=True,
        max_keypoints=2000,
        n_depths=48 if len(loaded) > 16 else 64,
        voxel=voxel,
        stride=2,
    )
    metrics = cloud_metrics(result["points"] * 1000.0, surface * 1000.0, TAUS, voxel=10.0)
    return {
        "n_views": len(loaded),
        "width": loaded[0]["size"][0],
        "n_points": int(len(result["points"])),
        "seconds": round(time.perf_counter() - started, 3),
        "metrics": metrics,
        "points": result["points"],
        "colors": result["colors"],
        "depth_maps": result["depth_maps"],
    }


def _fused(loaded, surface, model, voxel) -> dict:
    started = time.perf_counter()
    result = fuse_views(
        [view["image"] for view in loaded],
        [view["R"] for view in loaded],
        [view["t"] for view in loaded],
        [view["K"] for view in loaded],
        model,
        voxel=voxel,
        n_depths=48 if len(loaded) > 16 else 64,
        min_agree=1,
    )
    metrics = cloud_metrics(result["points"] * 1000.0, surface * 1000.0, TAUS, voxel=10.0)
    row = {
        "n_views": len(loaded),
        "width": loaded[0]["size"][0],
        "n_points": int(len(result["points"])),
        "n_sweep_points": result["n_sweep_points"],
        "n_holes_kept": result["n_holes_kept"],
        "n_hole_candidates": result["n_hole_candidates"],
        "fusion": result["fusion"],
        "seconds": round(time.perf_counter() - started, 3),
        "metrics": metrics,
    }
    return {
        "row": row,
        "preview": {
            "points": result["points"],
            "colors": result["colors"],
            "depth_maps": result["depth_maps"],
        },
    }


def _sfm_ablation() -> dict:
    seed_everything(0)
    loaded, gt = _load("pipes", 14, 640, 0.01)
    surface, _c, _e = voxel_downsample(observed_surface(gt, loaded, 320), 0.01)
    started = time.perf_counter()
    result = run_reconstruction(
        [view["image"] for view in loaded],
        [view["K"] for view in loaded],
        feature="sift",
        method="plane_sweep",
        gt_rotations=[view["R"] for view in loaded],
        gt_translations=[view["t"] for view in loaded],
        use_gt_poses=False,
        max_keypoints=2000,
        n_depths=64,
        voxel=0.01,
        stride=2,
    )
    metrics = None
    if len(result["points"]) and len(surface):
        metrics = cloud_metrics(result["points"] * 1000.0, surface * 1000.0, TAUS, voxel=10.0)
    pose = result["pose_error"] or {}
    return {
        "scene": "pipes",
        "method": "plane_sweep",
        "poses": "sfm",
        "n_views": len(loaded),
        "width": 640,
        "n_points": int(len(result["points"])),
        "seconds": round(time.perf_counter() - started, 3),
        "metrics": metrics,
        "sfm_registered": result["sfm"]["n_registered"],
        "sfm_reproj_median_px": result["sfm"]["reproj_median_px"],
        "scale": pose.get("scale"),
        "rotation_median_deg": pose.get("rotation_median_deg"),
        "center_rmse_mm": None if pose.get("center_rmse") is None else pose["center_rmse"] * 1000.0,
    }


def _plate_study() -> dict:
    reference, _faces = plate_cloud(1.5)
    normals = estimate_normals(reference, k=12)
    sizes = [0.5, 1.0, 2.0, 3.0, 5.0]
    tolerances = [0.5, 1.0, 2.0, 4.0]
    trials = []
    centers = np.array(
        [[78.0, 52.0], [90.0, 24.0], [70.0, 40.0], [100.0, 55.0], [84.0, 36.0], [95.0, 48.0], [72.0, 58.0], [88.0, 30.0]]
    )
    for kind in ("clean", "dent", "bump", "missing"):
        values = [0.0] if kind == "clean" else sizes
        for size in values:
            for seed_index in range(8):
                rng = np.random.default_rng(1000 + seed_index * 17 + int(size * 10) + (0 if kind == "clean" else 3))
                center = centers[seed_index]
                radius = 0.0 if kind == "clean" else (float(size) if kind == "missing" else max(3.0, 2.0 * float(size)))
                depth = 0.0 if kind in {"clean", "missing"} else float(size)
                scan = reference.copy() if kind == "clean" else apply_defect(reference, kind, center, radius, depth)[0]
                scan = scan + rng.normal(0.0, 0.15, size=scan.shape)
                axis = rng.normal(size=3)
                axis = axis / np.linalg.norm(axis)
                theta = np.deg2rad(float(rng.uniform(-20.0, 20.0)))
                rotation = _axis_angle(axis, theta)
                translation = rng.uniform(-12.0, 12.0, size=3)
                moved = apply_rigid(scan, rotation, translation)
                started = time.perf_counter()
                registration = global_register(
                    moved,
                    reference,
                    voxel=2.5,
                    feature_radius=8.0,
                    inlier_thresh=5.0,
                    fine_thresh=1.5,
                    iterations=200,
                    seed=seed_index,
                    symmetry=True,
                )
                aligned = apply_rigid(moved, registration["R"], registration["t"])
                seconds = time.perf_counter() - started
                rot_err = rotation_angle_deg(registration["R"] @ rotation)
                reports = {}
                if kind == "missing":
                    gaps = reference_gaps(reference, aligned)
                    for tolerance in tolerances:
                        clusters = cluster_mask(reference, gaps > tolerance, voxel=2.0, min_points=8)
                        reports[str(tolerance)] = {
                            "hit": _near(clusters, center, radius + 4.0),
                            "n_clusters": len(clusters),
                            "false_alarm": False,
                        }
                else:
                    tree_index = None
                    from scipy.spatial import cKDTree

                    tree = cKDTree(reference)
                    _dist, index = tree.query(aligned)
                    signed = np.sum((aligned - reference[index]) * normals[index], axis=1)
                    del tree_index
                    for tolerance in tolerances:
                        clusters = cluster_mask(aligned, np.abs(signed) > tolerance, voxel=2.0, min_points=8)
                        reports[str(tolerance)] = {
                            "hit": False if kind == "clean" else _near(clusters, center, radius + 4.0),
                            "n_clusters": len(clusters),
                            "false_alarm": bool(len(clusters) > 0) if kind == "clean" else False,
                        }
                trials.append(
                    {
                        "kind": kind,
                        "size_mm": float(size),
                        "radius_mm": float(radius),
                        "seed_index": seed_index,
                        "seconds": round(seconds, 4),
                        "rotation_error_deg": round(float(rot_err), 4),
                        "inlier_ratio": registration["inlier_ratio"],
                        "tolerances": reports,
                    }
                )
    summary = []
    for kind in ("dent", "bump", "missing", "clean"):
        for size in sorted({trial["size_mm"] for trial in trials if trial["kind"] == kind}):
            group = [trial for trial in trials if trial["kind"] == kind and trial["size_mm"] == size]
            by_tol = {}
            for tolerance in tolerances:
                key = str(tolerance)
                by_tol[key] = {
                    "hits": sum(1 for trial in group if trial["tolerances"][key]["hit"]),
                    "false_alarms": sum(1 for trial in group if trial["tolerances"][key]["false_alarm"]),
                    "trials": len(group),
                }
            summary.append({"kind": kind, "size_mm": size, "by_tolerance_mm": by_tol})
    clean = [trial for trial in trials if trial["kind"] == "clean"]
    return {
        "n_trials": len(trials),
        "median_seconds": float(np.median([trial["seconds"] for trial in trials])),
        "clean_false_alarms": {str(tol): sum(1 for trial in clean if trial["tolerances"][str(tol)]["false_alarm"]) for tol in tolerances},
        "clean_rotation_error_deg": [trial["rotation_error_deg"] for trial in clean],
        "summary": summary,
        "seed_count": 8,
    }


def _pipes_registration(preview) -> dict:
    points = preview["points"]
    surface = preview["surface"]
    rng = np.random.default_rng(0)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    theta = np.deg2rad(12.0)
    rotation = _axis_angle(axis, theta)
    translation = np.array([0.25, -0.15, 0.08])
    moved = apply_rigid(points, rotation, translation)
    started = time.perf_counter()
    registration = global_register(
        moved,
        surface,
        voxel=0.05,
        feature_radius=0.20,
        inlier_thresh=0.15,
        fine_thresh=0.04,
        iterations=200,
        seed=0,
        symmetry=False,
    )
    recovered_t = registration["R"] @ translation + registration["t"]
    return {
        "applied_rotation_deg": 12.0,
        "applied_translation_m": translation.tolist(),
        "recovered_rotation_error_deg": float(rotation_angle_deg(registration["R"] @ rotation)),
        "recovered_translation_error_m": float(np.linalg.norm(recovered_t)),
        "rmse_m": registration["rmse"],
        "inlier_ratio": registration["inlier_ratio"],
        "p90_m": registration.get("p90_mm"),
        "ok": registration["ok"],
        "n_hypotheses": registration.get("n_hypotheses"),
        "seconds": round(time.perf_counter() - started, 3),
        "target": "z-buffer of the laser in the pipes cameras, not the full scan",
    }


def _choose_hero(rows) -> dict:
    calibrated = [row for row in rows if row.get("poses") == "calibrated" and row.get("metrics")]
    def score(row):
        cell = row["metrics"]["fscore"].get("20") or {}
        return (cell.get("fscore") or 0.0, -(row["metrics"].get("completeness_median") or 1e9))
    best = max(calibrated, key=score)
    return {"scene": best["scene"], "method": best["method"], "f20": score(best)[0]}


def _write_assets(preview, hero, defects) -> None:
    points = preview["points"]
    colors = preview["colors"]
    if colors is None:
        colors = np.full((len(points), 3), 180, dtype=np.uint8)
    frames = turntable_frames(points, colors, n_frames=36, size=(720, 540), point_radius=2)
    write_gif(frames, ASSETS / "turntable.gif")
    write_mp4(frames, ASSETS / "turntable.mp4")
    surface = preview["surface"]
    loaded = preview["loaded"]
    centers = np.stack([(-view["R"].T @ view["t"]) for view in loaded])
    normals = orient_towards(surface, estimate_normals(surface, k=16), centers)
    from scipy.spatial import cKDTree

    _dist, index = cKDTree(surface).query(points)
    signed = np.sum((points - surface[index]) * normals[index], axis=1)
    heat = turntable_frames(points, colorize_signed(signed * 1000.0, 50.0), n_frames=36, size=(720, 540), point_radius=2)
    write_gif(heat, ASSETS / "heatmap.gif")
    keep = np.ones(len(points), dtype=bool)
    if len(points) > 120000:
        choice = np.random.default_rng(0).choice(len(points), 120000, replace=False)
        keep = np.zeros(len(points), dtype=bool)
        keep[choice] = True
    write_ply(
        ASSETS / "reconstruction.ply",
        points[keep],
        colors[keep],
        signed[keep],
        comment=f"{hero['scene']} {hero['method']}. xyz metres. deviation is signed metres.",
    )
    depths = preview["depth_maps"]
    counts = [int(np.isfinite(depth).sum()) for depth in depths]
    view = int(np.argmax(counts)) if counts else 0
    image = loaded[view]["image"]
    side_by_side(image, depths[view], None, ASSETS / "fused_depth.png")
    _defect_chart(defects)
    print("ply bytes", (ASSETS / "reconstruction.ply").stat().st_size, flush=True)


def _defect_chart(defects) -> None:
    series = {}
    xs = None
    for tolerance in ("0.5", "1.0", "2.0", "4.0"):
        pairs = []
        for row in defects["summary"]:
            if row["kind"] != "dent":
                continue
            cell = row["by_tolerance_mm"][tolerance]
            pairs.append((row["size_mm"], cell["hits"] / cell["trials"]))
        pairs.sort()
        xs = [item[0] for item in pairs]
        series[f"{tolerance} mm"] = [item[1] for item in pairs]
    line_chart(
        xs,
        series,
        "dent depth (mm)",
        "fraction of 8 seeds",
        ASSETS / "defect_detection.png",
        "Plate dents after the registration fix",
    )


def _previous_pipes(summary) -> dict:
    row = None
    for item in summary["rows"]:
        if item.get("id") == "pipes_calibrated_plane_sweep_sift_n14_w640":
            row = item
            break
    metrics = {} if row is None else row["metrics"]
    return {
        "median_accuracy_mm": metrics.get("accuracy_median"),
        "median_completeness_mm": metrics.get("completeness_median"),
        "chamfer_mm": metrics.get("chamfer"),
        "fscore_20mm": None if not metrics.get("fscore") else metrics["fscore"]["20"]["fscore"],
        "fscore_50mm": None if not metrics.get("fscore") else metrics["fscore"]["50"]["fscore"],
        "n_points": None if row is None else row.get("n_points"),
    }


def _public(row: dict) -> dict:
    return {key: value for key, value in row.items() if key not in {"points", "colors", "depth_maps"}}


def _brief(row) -> str:
    metrics = row.get("metrics") or {}
    cell = (metrics.get("fscore") or {}).get("20") or {}
    return (
        f"acc {metrics.get('accuracy_median')} comp {metrics.get('completeness_median')} "
        f"F20 {cell.get('fscore')} pts {row.get('n_points')}"
    )


def _near(clusters, center_xy, radius) -> bool:
    center = np.asarray(center_xy, dtype=np.float64)
    for cluster in clusters:
        if np.linalg.norm(cluster.mean(axis=0)[:2] - center) <= radius:
            return True
    return False


def _axis_angle(axis, theta) -> np.ndarray:
    skew = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(theta) * skew + (1 - np.cos(theta)) * (skew @ skew)


if __name__ == "__main__":
    main()
