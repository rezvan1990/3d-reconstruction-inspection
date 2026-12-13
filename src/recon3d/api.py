"""FastAPI service: reconstruct a zip of images, inspect a scan against a reference."""

from __future__ import annotations

import base64
import io
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from recon3d import __version__
from recon3d.alerts import dispatch_alert
from recon3d.geom import voxel_downsample
from recon3d.inspect import deviation_report
from recon3d.pipeline import run_reconstruction
from recon3d.plyio import read_ply, write_ply
from recon3d.register import estimate_normals, global_register
from recon3d.savings import estimate_cost
from recon3d.seed import seed_everything

app = FastAPI(title="recon3d", version=__version__)
MAX_IMAGES = 6
MAX_EDGE = 320


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/reconstruct")
async def reconstruct(
    images: UploadFile = File(...),
    focal_px: float | None = Form(default=None),
    feature: str = Form(default="sift"),
) -> dict:
    """Zip of images. Intrinsics are a pinhole prior unless focal_px is set.

    The reply is SfM bookkeeping and a small PLY. It is not a laser-comparison:
    a zip of photographs has no ground truth.
    """
    if feature not in {"sift", "akaze"}:
        raise HTTPException(status_code=400, detail="feature must be sift or akaze")
    payload = await images.read()
    decoded = _decode_zip(payload, MAX_IMAGES)
    if len(decoded) < 2:
        raise HTTPException(status_code=400, detail="need at least 2 images in the zip")
    pictures = []
    matrices = []
    for bgr in decoded:
        bgr, k_matrix = _resize_with_prior(bgr, MAX_EDGE, focal_px)
        pictures.append(bgr)
        matrices.append(k_matrix)
    seed_everything(0)
    result = run_reconstruction(
        pictures,
        matrices,
        feature=feature,
        method="plane_sweep",
        max_keypoints=800,
        pair_window=2,
        n_depths=16,
        voxel=_scene_voxel(pictures),
        stride=3,
    )
    points = result["points"]
    colors = result["colors"]
    if len(points) > 8000:
        points, colors, _extra = voxel_downsample(points, _scene_voxel(pictures) * 2, colors)
    tmp = Path("/tmp/recon3d_api.ply")
    write_ply(tmp, points, colors, comment="api reconstruction, arbitrary scale")
    encoded = base64.b64encode(tmp.read_bytes()).decode("ascii")
    return {
        "n_images": len(pictures),
        "truncated_to": MAX_IMAGES,
        "max_edge": MAX_EDGE,
        "focal_prior": "request focal_px" if focal_px is None else focal_px,
        "n_points": int(len(points)),
        "n_registered": result["sfm"]["n_registered"],
        "reproj_median_px": result["sfm"]["reproj_median_px"],
        "sparse_count": result["sparse_count"],
        "timings": result["timings"],
        "ply_base64": encoded,
        "note": "No ground truth was uploaded, so accuracy and Chamfer are not computed.",
    }


@app.get("/savings")
def savings(
    parts_per_shift: float = 40,
    shifts_per_year: float = 250,
    manual_minutes_per_part: float = 20,
    wage_usd_per_hour: float = 35,
    review_minutes_per_alert: float = 5,
    assumed_alert_rate: float = 0.1,
) -> dict:
    path = Path(os.environ.get("RECON_SUMMARY", "results/summary.json"))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="results/summary.json is not in the working directory")
    try:
        return estimate_cost(
            summary_path=path,
            parts_per_shift=parts_per_shift,
            shifts_per_year=shifts_per_year,
            manual_minutes_per_part=manual_minutes_per_part,
            wage_usd_per_hour=wage_usd_per_hour,
            review_minutes_per_alert=review_minutes_per_alert,
            assumed_alert_rate=assumed_alert_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _read_upload(payload: bytes) -> dict:
    tmp = Path("/tmp/recon3d_upload.ply")
    tmp.write_bytes(payload)
    try:
        return read_ply(tmp)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"could not read ply: {exc}") from exc


@app.post("/inspect")
async def inspect(
    scan: UploadFile = File(...),
    reference: UploadFile = File(...),
    tolerance: float = Form(...),
    max_fraction: float = Form(default=0.02),
) -> dict:
    if tolerance <= 0:
        raise HTTPException(status_code=400, detail="tolerance must be positive")
    scan_cloud = _read_upload(await scan.read())
    reference_cloud = _read_upload(await reference.read())
    scan_pts = scan_cloud["points"]
    ref_pts = reference_cloud["points"]
    if len(scan_pts) < 20 or len(ref_pts) < 20:
        raise HTTPException(status_code=400, detail="need at least 20 points in each cloud")
    extent = float(np.linalg.norm(ref_pts.max(0) - ref_pts.min(0)))
    voxel = max(extent / 80.0, 1e-6)
    registration = global_register(
        scan_pts,
        ref_pts,
        voxel=voxel,
        feature_radius=voxel * 4,
        inlier_thresh=voxel * 2.5,
        iterations=200,
        seed=0,
    )
    aligned = (registration["R"] @ scan_pts.T).T + registration["t"]
    normals = estimate_normals(ref_pts, k=12)
    report = deviation_report(
        aligned,
        ref_pts,
        normals,
        tolerance,
        cluster_voxel=voxel,
        min_cluster=8,
    )
    alerted = bool(report["fraction_out"] > max_fraction or report["n_clusters"] > 0)
    alert = None
    if alerted:
        alert = dispatch_alert(
            {
                "part": scan.filename or "scan",
                "tolerance": tolerance,
                "fraction_out": report["fraction_out"],
                "n_clusters": report["n_clusters"],
                "max_fraction": max_fraction,
            }
        )
    return {
        "tolerance": tolerance,
        "rmse": report["rmse"],
        "mean_abs": report["mean_abs"],
        "median_abs": report["median_abs"],
        "p95_abs": report["p95_abs"],
        "fraction_out": report["fraction_out"],
        "n_clusters": report["n_clusters"],
        "n_points": report["n_points"],
        "registration_ok": registration["ok"],
        "registration_rmse": registration["rmse"],
        "registration_inlier_ratio": registration["inlier_ratio"],
        "alerted": alerted,
        "alert": alert,
    }


def _decode_zip(payload: bytes, limit: int) -> list[np.ndarray]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="not a zip file") from exc
    images = []
    names = sorted(name for name in archive.namelist() if name.lower().endswith((".png", ".jpg", ".jpeg")))
    for name in names[:limit]:
        decoded = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is not None:
            images.append(decoded)
    return images


def _resize_with_prior(image: np.ndarray, max_edge: int, focal_px: float | None) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(8, int(round(width * scale))), max(8, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        height, width = image.shape[:2]
    focal = float(focal_px) * scale if focal_px is not None else 1.2 * max(height, width)
    k_matrix = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    return image, k_matrix


def _scene_voxel(images: list[np.ndarray]) -> float:
    # The prior focal is ~1.2 widths, so a pixel at depth ~ a few widths is a small step.
    # A voxel of 0.01 in that arbitrary unit keeps the API response small.
    return 0.02
