"""The seeded ETH3D run behind results/*.json and assets/*.

Each configuration is seeded again with seed 0, so the order of the list
does not change a row. Rows are appended to results/runs.jsonl as they finish.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from recon3d import __version__
from recon3d.alerts import dispatch_alert
from recon3d.defects import apply_defect, plate_cloud
from recon3d.eth3d import (
    load_ground_truth,
    load_images,
    load_views,
    observed_surface,
    select_nested,
)
from recon3d.geom import apply_rigid, rotation_angle_deg, voxel_downsample
from recon3d.inspect import cluster_mask, reference_gaps
from recon3d.metrics import cloud_metrics
from recon3d.mono import MidasSmall
from recon3d.pipeline import run_reconstruction
from recon3d.plyio import write_ply
from recon3d.register import estimate_normals, global_register, orient_towards
from recon3d.render import (
    architecture_png,
    bar_chart,
    colorize_signed,
    line_chart,
    side_by_side,
    turntable_frames,
    write_gif,
    write_mp4,
)
from recon3d.seed import seed_everything
from recon3d.synthetic import look_at, make_texture, render_box

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "eth3d" / "raw"
RESULTS = REPO / "results"
ASSETS = REPO / "assets"
MIDAS = REPO / "models" / "midas_v21_small.onnx"
TAUS_MM = [10, 20, 50, 100, 200]
SEED = 0


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    done = _load_done()
    environment = _environment()
    (RESULTS / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    midas = MidasSmall(MIDAS) if MIDAS.is_file() else None
    scenes = _prepare_scenes()
    previews: dict[str, dict] = {}
    rows: list[dict] = list(done.values())
    for spec in _specs():
        if spec["id"] in done:
            print("skip", spec["id"], flush=True)
            continue
        print("run", spec["id"], flush=True)
        seed_everything(SEED)
        row, preview = _execute(spec, scenes, midas)
        rows.append(row)
        _append_row(row)
        done[spec["id"]] = row
        if preview is not None:
            previews[spec["id"]] = preview
        print(
            " ",
            spec["id"],
            "points",
            row.get("n_points"),
            "acc_mm",
            None if not row.get("metrics") else row["metrics"].get("accuracy_median"),
            "s",
            None if not row.get("timings") else round(row["timings"].get("total_s", 0), 1),
            flush=True,
        )
    synthetic = _synthetic_box()
    (RESULTS / "synthetic_box.json").write_text(json.dumps(synthetic, indent=2), encoding="utf-8")
    print("synthetic chamfer_mm", synthetic.get("metrics", {}).get("chamfer"), flush=True)
    defects = _defect_study()
    (RESULTS / "defects.json").write_text(json.dumps(defects, indent=2), encoding="utf-8")
    print("defects done", defects["n_trials"], "inspect_s", defects["median_seconds"], flush=True)
    summary = _summarize(rows, synthetic, defects, environment)
    _figures(rows, previews, scenes, summary, defects)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote", RESULTS / "summary.json", flush=True)


def _specs() -> list[dict]:
    specs = []
    for n_views in (10, 20, 40):
        specs.append(_spec("delivery", n_views, 480, "sift", "plane_sweep", True))
        specs.append(_spec("delivery", n_views, 480, "sift", "plane_sweep", False))
    specs.append(_spec("delivery", 20, 480, "sift", "midas", True))
    specs.append(_spec("delivery", 20, 480, "sift", "midas", False))
    specs.append(_spec("delivery", 20, 320, "sift", "plane_sweep", True))
    specs.append(_spec("delivery", 20, 640, "sift", "plane_sweep", True))
    specs.append(_spec("delivery", 20, 480, "akaze", "plane_sweep", False))
    specs.append(_spec("pipes", 14, 640, "sift", "plane_sweep", True))
    specs.append(_spec("pipes", 14, 640, "sift", "plane_sweep", False))
    specs.append(_spec("pipes", 14, 640, "sift", "midas", True))
    specs.append(_spec("pipes", 14, 640, "sift", "midas", False))
    specs.append(_spec("pipes", 14, 400, "sift", "plane_sweep", True))
    return specs


def _spec(scene, n_views, width, feature, method, gt_poses) -> dict:
    pose = "calibrated" if gt_poses else "sfm"
    return {
        "id": f"{scene}_{pose}_{method}_{feature}_n{n_views}_w{width}",
        "scene": scene,
        "n_views": n_views,
        "width": width,
        "feature": feature,
        "method": method,
        "gt_poses": gt_poses,
    }


def _prepare_scenes() -> dict:
    prepared = {}
    for name, voxel in (("delivery_area", 0.02), ("pipes", 0.01)):
        root = DATA / name
        views = load_views(root)
        print("load", name, "views", len(views), flush=True)
        gt = load_ground_truth(root, voxel=voxel)
        print(" ", name, "gt", len(gt), flush=True)
        prepared[name.split("_")[0] if name != "delivery_area" else "delivery"] = {
            "root": root,
            "views": views,
            "gt": gt,
            "voxel_m": voxel,
        }
    return prepared


def _execute(spec: dict, scenes: dict, midas: MidasSmall | None) -> tuple[dict, dict | None]:
    scene = scenes[spec["scene"]]
    if spec["scene"] == "delivery":
        chosen = select_nested(scene["views"], [spec["n_views"]])[spec["n_views"]]
    else:
        chosen = sorted(scene["views"], key=lambda view: view["name"])[: spec["n_views"]]
    cache = scene.setdefault("image_cache", {})
    cache_key = (spec["width"], tuple(view["name"] for view in chosen))
    if cache_key not in cache:
        cache[cache_key] = load_images(chosen, spec["width"])
    loaded = cache[cache_key]
    try:
        result = run_reconstruction(
            [view["image"] for view in loaded],
            [view["K"] for view in loaded],
            feature=spec["feature"],
            method=spec["method"],
            gt_rotations=[view["R"] for view in loaded],
            gt_translations=[view["t"] for view in loaded],
            use_gt_poses=spec["gt_poses"],
            max_keypoints=2500,
            pair_window=3,
            n_depths=48 if spec["scene"] == "delivery" else 64,
            voxel=scene["voxel_m"],
            stride=2,
            midas_model=midas,
        )
    except Exception as exc:  # noqa: BLE001 — one failed configuration is a result, not a crash
        return {**_public_spec(spec), "error": f"{type(exc).__name__}: {exc}"}, None
    surface = observed_surface(scene["gt"], loaded, long_edge=320)
    surface, _colors, _extra = voxel_downsample(surface, scene["voxel_m"])
    metrics = None
    if len(result["points"]) and len(surface):
        metrics = cloud_metrics(
            result["points"] * 1000.0,
            surface * 1000.0,
            TAUS_MM,
            voxel=10.0 if spec["scene"] == "pipes" else 20.0,
        )
    row = {
        **_public_spec(spec),
        "n_input_views": len(loaded),
        "folder": loaded[0]["folder"],
        "n_points": int(len(result["points"])),
        "n_points_raw": result["n_points_raw"],
        "sparse_count": result["sparse_count"],
        "n_verified_pairs": result["n_verified_pairs"],
        "n_keypoints_median": _median_int(result["n_keypoints"]),
        "sfm": result["sfm"],
        "pose_error": _pose_public(result["pose_error"]),
        "timings": {key: round(value, 4) for key, value in result["timings"].items()},
        "n_reference": int(len(surface)),
        "metrics": metrics,
        "reference_voxel_m": scene["voxel_m"],
        "metric_voxel_mm": 10.0 if spec["scene"] == "pipes" else 20.0,
        "seed": SEED,
    }
    preview = None
    keep = spec["id"] in {
        "pipes_calibrated_plane_sweep_sift_n14_w640",
        "pipes_sfm_plane_sweep_sift_n14_w640",
        "pipes_calibrated_midas_sift_n14_w640",
        "delivery_calibrated_plane_sweep_sift_n20_w480",
    }
    if keep:
        preview = {
            "spec": spec,
            "loaded": loaded,
            "points": result["points"],
            "colors": result["colors"],
            "depth_maps": result["depth_maps"],
            "surface": surface,
            "gt_rotations": [view["R"] for view in loaded],
            "gt_translations": [view["t"] for view in loaded],
        }
    return row, preview


def _synthetic_box() -> dict:
    seed_everything(SEED)
    width, height = 240, 180
    k_matrix = np.array([[280.0, 0, width / 2], [0, 280.0, height / 2], [0, 0, 1]], dtype=np.float64)
    textures = [make_texture(180, 180, seed=20 + i) for i in range(6)]
    bmin = np.array([-0.40, -0.28, 1.20])
    bmax = np.array([0.40, 0.28, 1.80])
    target = (bmin + bmax) / 2
    eyes = np.array(
        [
            [0.0, 0.0, 0.15],
            [0.7, 0.05, 0.35],
            [-0.65, -0.05, 0.40],
            [0.1, 0.5, 0.25],
            [0.45, -0.35, 0.30],
            [-0.2, 0.15, 0.2],
        ]
    )
    images, rotations, translations = [], [], []
    for eye in eyes:
        rotation, translation = look_at(eye, target)
        images.append(render_box(k_matrix, rotation, translation, textures, bmin, bmax, width, height))
        rotations.append(rotation)
        translations.append(translation)
    result = run_reconstruction(
        images,
        [k_matrix.copy() for _ in eyes],
        feature="sift",
        method="plane_sweep",
        gt_rotations=rotations,
        gt_translations=translations,
        use_gt_poses=True,
        max_keypoints=2000,
        n_depths=32,
        voxel=0.004,
        stride=2,
    )
    surface = _box_surface(bmin, bmax, spacing=0.008)
    metrics = cloud_metrics(result["points"] * 1000.0, surface * 1000.0, [1, 2, 5, 10], voxel=4.0)
    return {
        "scene": "synthetic_box",
        "description": (
            "Six known cameras around a textured box. Plane-sweep uses the true poses. "
            "Distances are millimetres. The box is about 0.8 m wide and 0.6 m deep."
        ),
        "n_views": 6,
        "width": width,
        "n_points": int(len(result["points"])),
        "timings": {key: round(value, 4) for key, value in result["timings"].items()},
        "metrics": metrics,
        "seed": SEED,
        "sfm_reproj_not_used": True,
    }


def _box_surface(bmin: np.ndarray, bmax: np.ndarray, spacing: float) -> np.ndarray:
    chunks = []
    axes = [0, 1, 2]
    for axis in axes:
        for value in (bmin[axis], bmax[axis]):
            ranges = []
            for other in axes:
                if other == axis:
                    continue
                ranges.append(np.arange(bmin[other], bmax[other] + 1e-9, spacing))
            gx, gy = np.meshgrid(ranges[0], ranges[1])
            pts = np.zeros((gx.size, 3))
            others = [a for a in axes if a != axis]
            pts[:, others[0]] = gx.ravel()
            pts[:, others[1]] = gy.ravel()
            pts[:, axis] = value
            chunks.append(pts)
    return np.concatenate(chunks, axis=0)


def _defect_study() -> dict:
    seed_everything(SEED)
    reference, _faces = plate_cloud(spacing=1.5)
    normals = estimate_normals(reference, k=12)
    rng = np.random.default_rng(SEED)
    depths = [0.5, 1.0, 2.0, 4.0, 8.0]
    missing_radii = [4.0, 8.0, 16.0]
    tolerances = [0.5, 1.0, 2.0, 4.0]
    n_seeds = 5
    trials = []
    # Top face is z=10. Keep defects away from the boss at (36, 28) and the edges.
    centers = np.array([[78.0, 52.0], [90.0, 24.0], [70.0, 40.0], [100.0, 55.0], [84.0, 36.0]])
    for kind in ("clean", "dent", "bump", "missing"):
        sizes = [0.0] if kind == "clean" else (missing_radii if kind == "missing" else depths)
        for size in sizes:
            for seed_index in range(n_seeds):
                center = centers[seed_index]
                radius = 0.0 if kind == "clean" else (float(size) if kind == "missing" else max(4.0, 2.2 * float(size)))
                depth = 0.0 if kind in {"clean", "missing"} else float(size)
                if kind == "clean":
                    scan = reference.copy()
                    changed = np.zeros(len(reference), dtype=bool)
                else:
                    scan, changed = apply_defect(reference, kind, center, radius, depth)
                noise = rng.normal(0.0, 0.15, size=scan.shape)
                scan = scan + noise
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
                    iterations=200,
                    seed=SEED + seed_index,
                )
                aligned = apply_rigid(moved, registration["R"], registration["t"])
                seconds = time.perf_counter() - started
                rot_err = rotation_angle_deg(registration["R"] @ rotation)
                signed = None
                gaps = None
                reports = {}
                if kind in {"dent", "bump", "clean"}:
                    signed_values = _signed(aligned, reference, normals)
                    for tolerance in tolerances:
                        outliers = np.abs(signed_values) > tolerance
                        clusters = cluster_mask(aligned, outliers, voxel=2.0, min_points=8)
                        hit = _near_center(clusters, np.array([center[0], center[1], 10.0]), radius + 4.0) if kind != "clean" else False
                        reports[str(tolerance)] = {
                            "fraction_out": float(np.mean(outliers)),
                            "n_clusters": len(clusters),
                            "hit": bool(hit) if kind != "clean" else False,
                            "false_alarm": bool(len(clusters) > 0) if kind == "clean" else False,
                        }
                else:
                    gaps = reference_gaps(reference, aligned)
                    for tolerance in tolerances:
                        outliers = gaps > tolerance
                        clusters = cluster_mask(reference, outliers, voxel=2.0, min_points=8)
                        hit = _near_center(clusters, np.array([center[0], center[1], 10.0]), radius + 4.0)
                        reports[str(tolerance)] = {
                            "fraction_out": float(np.mean(outliers)),
                            "n_clusters": len(clusters),
                            "hit": bool(hit),
                            "false_alarm": False,
                        }
                del signed, gaps, changed
                trials.append(
                    {
                        "kind": kind,
                        "size_mm": float(size),
                        "radius_mm": float(radius),
                        "depth_mm": float(depth),
                        "seed_index": seed_index,
                        "seconds": round(seconds, 4),
                        "registration_ok": bool(registration["ok"]),
                        "rotation_error_deg": round(rot_err, 4),
                        "registration_rmse_mm": None if registration["rmse"] is None else round(registration["rmse"], 4),
                        "tolerances": reports,
                    }
                )
    return _aggregate_defects(trials, tolerances)


def _aggregate_defects(trials: list[dict], tolerances: list[float]) -> dict:
    seconds = [trial["seconds"] for trial in trials]
    summary = []
    for kind in ("dent", "bump", "missing", "clean"):
        for size in sorted({trial["size_mm"] for trial in trials if trial["kind"] == kind}):
            group = [trial for trial in trials if trial["kind"] == kind and trial["size_mm"] == size]
            by_tol = {}
            for tolerance in tolerances:
                key = str(tolerance)
                hits = sum(1 for trial in group if trial["tolerances"][key]["hit"])
                alarms = sum(1 for trial in group if trial["tolerances"][key]["false_alarm"])
                registered = sum(1 for trial in group if trial["rotation_error_deg"] < 2.0)
                by_tol[key] = {
                    "hits": hits,
                    "trials": len(group),
                    "hit_rate": hits / len(group) if group else None,
                    "false_alarms": alarms,
                    "registration_within_2deg": registered,
                }
            summary.append({"kind": kind, "size_mm": size, "n": len(group), "by_tolerance_mm": by_tol})
    return {
        "plate_mm": "120 x 80 x 10 with an 8 mm radius boss",
        "noise_mm": 0.15,
        "pose": "uniform axis, rotation within ±20 deg, translation within ±12 mm",
        "n_trials": len(trials),
        "median_seconds": float(np.median(seconds)),
        "mean_seconds": float(np.mean(seconds)),
        "summary": summary,
        "trials": trials,
        "seed": SEED,
    }


def _figures(rows, previews, scenes, summary, defects) -> None:
    architecture_png(ASSETS / "architecture.png")
    _chart_comparison(rows)
    _chart_views(rows)
    _chart_resolution(rows)
    _chart_defects(defects)
    hero_id = "pipes_calibrated_plane_sweep_sift_n14_w640"
    hero = previews.get(hero_id)
    if hero is None:
        print("no hero preview; figures that need the cloud were skipped", flush=True)
        return
    points, colors = hero["points"], hero["colors"]
    if colors is None:
        colors = np.full((len(points), 3), 180, dtype=np.uint8)
    frames = turntable_frames(points, colors, n_frames=36, size=(720, 540), point_radius=2)
    write_gif(frames, ASSETS / "turntable.gif")
    write_mp4(frames, ASSETS / "turntable.mp4")
    surface = hero["surface"]
    centers = np.stack(
        [(-rotation.T @ translation) for rotation, translation in zip(hero["gt_rotations"], hero["gt_translations"], strict=True)]
    )
    normals = estimate_normals(surface, k=16)
    normals = orient_towards(surface, normals, centers)
    signed = _signed(points, surface, normals)
    heat_colors = colorize_signed(signed * 1000.0, limit=50.0)
    heat_frames = turntable_frames(points, heat_colors, n_frames=36, size=(720, 540), point_radius=2)
    write_gif(heat_frames, ASSETS / "heatmap.gif")
    # Registration of a perturbed copy, reported in the summary file separately.
    _perturbed_registration(points, surface, summary)
    _write_hero_ply(points, colors, signed)
    _side_panels(previews)
    # Real inspection alert at 50 mm, using the fraction from this cloud.
    fraction_50 = float(np.mean(np.abs(signed) > 0.050))
    alert = dispatch_alert(
        {
            "part": "pipes",
            "tolerance_m": 0.05,
            "fraction_out": fraction_50,
            "n_points": int(len(points)),
            "source": hero_id,
        }
    )
    summary["pipes_inspection"] = {
        "source": hero_id,
        "tolerance_m": [0.02, 0.05, 0.10],
        "fraction_out": {
            "0.02": float(np.mean(np.abs(signed) > 0.02)),
            "0.05": fraction_50,
            "0.10": float(np.mean(np.abs(signed) > 0.10)),
        },
        "rmse_mm": float(np.sqrt(np.mean((signed * 1000.0) ** 2))),
        "median_abs_mm": float(np.median(np.abs(signed) * 1000.0)),
        "alert": alert,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _perturbed_registration(points, surface, summary) -> None:
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    axis = rng.normal(size=3)
    axis = axis / np.linalg.norm(axis)
    theta = np.deg2rad(12.0)
    rotation = _axis_angle(axis, theta)
    translation = np.array([0.25, -0.15, 0.08])
    moved = apply_rigid(points, rotation, translation)
    started = time.perf_counter()
    registration = global_register(
        moved, surface, voxel=0.04, feature_radius=0.15, inlier_thresh=0.08, iterations=300, seed=SEED
    )
    seconds = time.perf_counter() - started
    summary["pipes_registration"] = {
        "applied_rotation_deg": 12.0,
        "applied_translation_m": translation.tolist(),
        "recovered_rotation_error_deg": rotation_angle_deg(registration["R"] @ rotation),
        "rmse_m": registration["rmse"],
        "inlier_ratio": registration["inlier_ratio"],
        "ok": registration["ok"],
        "seconds": seconds,
        "note": "The perturbation is applied to the reconstruction, then RANSAC+ICP aligns it to the laser surface.",
    }


def _write_hero_ply(points, colors, signed) -> None:
    keep = np.ones(len(points), dtype=bool)
    if len(points) > 120000:
        rng = np.random.default_rng(SEED)
        choice = rng.choice(len(points), size=120000, replace=False)
        keep = np.zeros(len(points), dtype=bool)
        keep[choice] = True
    path = ASSETS / "reconstruction.ply"
    write_ply(
        path,
        points[keep],
        colors[keep],
        signed[keep],
        comment="ETH3D pipes, calibrated plane-sweep. xyz metres. deviation is signed metres vs the laser z-buffer.",
    )
    print("ply", path, "bytes", path.stat().st_size, "points", int(keep.sum()), flush=True)


def _side_panels(previews: dict) -> None:
    hero = previews.get("pipes_calibrated_plane_sweep_sift_n14_w640")
    midas = previews.get("pipes_calibrated_midas_sift_n14_w640")
    delivery = previews.get("delivery_calibrated_plane_sweep_sift_n20_w480")
    if hero is not None:
        _save_panel(hero, ASSETS / "pipes_sweep.png", midas)
    if delivery is not None:
        _save_panel(delivery, ASSETS / "delivery_sweep.png", None)


def _save_panel(preview: dict, path: Path, midas_preview: dict | None) -> None:
    depths = preview["depth_maps"]
    counts = [int(np.isfinite(depth).sum()) for depth in depths]
    index = int(np.argmax(counts)) if counts else 0
    image = preview["loaded"][index]["image"]
    depth = depths[index]
    recon = _project_cloud(
        preview["points"],
        preview["colors"],
        preview["gt_rotations"][index],
        preview["gt_translations"][index],
        preview["loaded"][index]["K"],
        image.shape[1],
        image.shape[0],
    )
    side_by_side(image, depth, recon[:, :, ::-1], path)
    if midas_preview is not None and midas_preview["depth_maps"]:
        midas_depth = midas_preview["depth_maps"][min(index, len(midas_preview["depth_maps"]) - 1)]
        side_by_side(image, midas_depth, recon[:, :, ::-1], ASSETS / "pipes_midas.png")


def _project_cloud(points, colors, rotation, translation, k_matrix, width, height):
    from recon3d.geom import project_points

    if colors is None:
        colors = np.full((len(points), 3), 180, dtype=np.uint8)
    pixels, depth = project_points(points, rotation, translation, k_matrix)
    finite = np.isfinite(pixels[:, 0]) & np.isfinite(pixels[:, 1]) & np.isfinite(depth)
    ui = np.full(len(points), -1, dtype=np.int32)
    vi = np.full(len(points), -1, dtype=np.int32)
    ui[finite] = np.rint(pixels[finite, 0]).astype(np.int32)
    vi[finite] = np.rint(pixels[finite, 1]).astype(np.int32)
    inside = finite & (depth > 0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if not np.any(inside):
        return image
    order = np.argsort(-depth[inside])
    take = np.flatnonzero(inside)[order]
    image[vi[take], ui[take]] = colors[take]
    return image


def _chart_comparison(rows: list[dict]) -> None:
    wanted = [
        ("pipes", "calibrated", "plane_sweep", "sweep, calibrated"),
        ("pipes", "sfm", "plane_sweep", "sweep, SfM"),
        ("pipes", "calibrated", "midas", "MiDaS, calibrated"),
        ("pipes", "sfm", "midas", "MiDaS, SfM"),
    ]
    labels, acc, comp, f20 = [], [], [], []
    for scene, pose, method, label in wanted:
        row = _find(rows, scene=scene, poses=pose, method=method, feature="sift", n_views=14, width=640)
        labels.append(label)
        acc.append(_metric(row, "accuracy_median"))
        comp.append(_metric(row, "completeness_median"))
        f20.append(_fscore(row, 20))
    bar_chart(
        labels,
        {"accuracy median mm": acc, "completeness median mm": comp},
        "millimetres",
        ASSETS / "pipes_comparison.png",
        "ETH3D pipes, 14 views, long edge 640",
    )
    bar_chart(labels, {"F-score at 20 mm": f20}, "F-score", ASSETS / "pipes_fscore.png", "ETH3D pipes, F-score at 20 mm")


def _chart_views(rows: list[dict]) -> None:
    xs = [10, 20, 40]
    accuracy = []
    completeness = []
    for n_views in xs:
        row = _find(
            rows,
            scene="delivery",
            poses="calibrated",
            method="plane_sweep",
            feature="sift",
            n_views=n_views,
            width=480,
        )
        accuracy.append(_metric(row, "accuracy_median"))
        completeness.append(_metric(row, "completeness_median"))
    line_chart(
        xs,
        {"median accuracy": accuracy, "median completeness": completeness},
        "input views",
        "millimetres",
        ASSETS / "views_ablation.png",
        "Delivery rig, calibrated sweep, long edge 480",
    )


def _chart_resolution(rows: list[dict]) -> None:
    labels, values = [], []
    for width in (320, 480, 640):
        row = _find(rows, scene="delivery", poses="calibrated", method="plane_sweep", feature="sift", n_views=20, width=width)
        labels.append(str(width))
        values.append(_metric(row, "accuracy_median"))
    akaze = _find(rows, scene="delivery", poses="sfm", method="plane_sweep", feature="akaze", n_views=20, width=480)
    sift = _find(rows, scene="delivery", poses="sfm", method="plane_sweep", feature="sift", n_views=20, width=480)
    bar_chart(labels, {"median accuracy mm": values}, "millimetres", ASSETS / "resolution.png", "Delivery, calibrated sweep, 20 views")
    bar_chart(
        ["SIFT", "AKAZE"],
        {"median accuracy mm": [_metric(sift, "accuracy_median"), _metric(akaze, "accuracy_median")]},
        "millimetres",
        ASSETS / "features.png",
        "Delivery, SfM + sweep, 20 views, long edge 480",
    )


def _chart_defects(defects: dict) -> None:
    # Detection rate vs depth for dents, one line per tolerance.
    series = {}
    for tolerance in ("0.5", "1.0", "2.0", "4.0"):
        xs = []
        ys = []
        for row in defects["summary"]:
            if row["kind"] != "dent":
                continue
            xs.append(row["size_mm"])
            ys.append(row["by_tolerance_mm"][tolerance]["hit_rate"])
        order = np.argsort(xs)
        series[f"{tolerance} mm tol"] = [ys[int(i)] for i in order]
        if "xs" not in series:
            series_xs = [xs[int(i)] for i in order]
    line_chart(
        series_xs,
        {key: value for key, value in series.items() if key != "xs"},
        "dent depth (mm)",
        "fraction of 5 seeds",
        ASSETS / "defect_detection.png",
        "Synthetic plate, dent detection",
    )


def _summarize(rows, synthetic, defects, environment) -> dict:
    pipes_times = [
        row["timings"]["total_s"]
        for row in rows
        if row.get("scene") == "pipes" and row.get("method") == "plane_sweep" and row.get("timings")
    ]
    return {
        "version": __version__,
        "seed": SEED,
        "environment": environment,
        "n_rows": len(rows),
        "rows": rows,
        "synthetic_box": {
            "chamfer_mm": None if not synthetic.get("metrics") else synthetic["metrics"].get("chamfer"),
            "accuracy_median_mm": None if not synthetic.get("metrics") else synthetic["metrics"].get("accuracy_median"),
            "seconds": None if not synthetic.get("timings") else synthetic["timings"].get("total_s"),
        },
        "measured_seconds": {
            "reconstruct_s": float(np.median(pipes_times)) if pipes_times else None,
            "reconstruct_note": "Median wall time of the ETH3D pipes plane-sweep runs in this file (14 views).",
            "inspect_s": defects["median_seconds"],
            "inspect_note": "Median wall time of RANSAC+ICP plus deviation on the synthetic plate trials.",
        },
    }


def _find(rows, **kwargs):
    for row in rows:
        if all(row.get(key) == value for key, value in kwargs.items()):
            return row
    return None


def _metric(row, name: str) -> float:
    if not row or not row.get("metrics") or row["metrics"].get(name) is None:
        return float("nan")
    return float(row["metrics"][name])


def _fscore(row, tau: float) -> float:
    if not row or not row.get("metrics"):
        return float("nan")
    cell = row["metrics"]["fscore"].get(str(tau))
    if not cell:
        return float("nan")
    return float(cell["fscore"])


def _signed(scan, reference, normals):
    from scipy.spatial import cKDTree

    tree = cKDTree(reference)
    _dist, index = tree.query(scan)
    return np.sum((scan - reference[index]) * normals[index], axis=1)


def _near_center(clusters: list[np.ndarray], center: np.ndarray, radius: float) -> bool:
    for cluster in clusters:
        centroid = cluster.mean(axis=0)
        if np.linalg.norm(centroid[:2] - center[:2]) <= radius:
            return True
    return False


def _axis_angle(axis: np.ndarray, theta: float) -> np.ndarray:
    skew = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)


def _public_spec(spec: dict) -> dict:
    return {
        "id": spec["id"],
        "scene": spec["scene"],
        "n_views": spec["n_views"],
        "width": spec["width"],
        "feature": spec["feature"],
        "method": spec["method"],
        "poses": "calibrated" if spec["gt_poses"] else "sfm",
    }


def _pose_public(pose) -> dict | None:
    if not pose:
        return None
    return {
        "n_cameras": pose.get("n_cameras"),
        "scale": pose.get("scale"),
        "rotation_median_deg": pose.get("rotation_median_deg"),
        "rotation_mean_deg": pose.get("rotation_mean_deg"),
        "center_rmse_m": pose.get("center_rmse"),
        "center_rmse_mm": None if pose.get("center_rmse") is None else pose["center_rmse"] * 1000.0,
    }


def _median_int(values: list[int]) -> float | None:
    if not values:
        return None
    return float(np.median(values))


def _load_done() -> dict[str, dict]:
    path = RESULTS / "runs.jsonl"
    done = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "id" in row:
            done[row["id"]] = row
    return done


def _append_row(row: dict) -> None:
    with (RESULTS / "runs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def _environment() -> dict:
    digest = None
    if MIDAS.is_file():
        digest = hashlib.sha256(MIDAS.read_bytes()).hexdigest()
    return {
        "version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "midas_onnx": str(MIDAS),
        "midas_sha256": digest,
        "midas_source": "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
        "datasets": {
            "delivery_area": "https://www.eth3d.net/data/delivery_area_rig_undistorted.7z",
            "delivery_area_gt": "https://www.eth3d.net/data/delivery_area_rig_scan_eval.7z",
            "pipes": "https://www.eth3d.net/data/pipes_dslr_undistorted.7z",
            "pipes_gt": "https://www.eth3d.net/data/pipes_dslr_scan_eval.7z",
        },
    }


if __name__ == "__main__":
    main()
