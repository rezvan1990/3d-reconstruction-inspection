"""COLMAP text cameras.txt / images.txt, the format ETH3D publishes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from recon3d.geom import qvec_to_rotmat


def read_cameras_txt(path: str | Path) -> dict[int, dict]:
    cameras: dict[int, dict] = {}
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(v) for v in parts[4:]]
            if model != "PINHOLE":
                raise ValueError(f"camera {camera_id} is {model}; this loader expects PINHOLE")
            fx, fy, cx, cy = params[:4]
            k_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            cameras[camera_id] = {
                "id": camera_id,
                "model": model,
                "width": width,
                "height": height,
                "K": k_matrix,
            }
    return cameras


def read_images_txt(path: str | Path) -> list[dict]:
    """Extrinsics only. The keypoint line that follows each pose line is skipped."""
    kept: list[str] = []
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            kept.append(line)
    images: list[dict] = []
    index = 0
    while index < len(kept):
        parts = kept[index].split()
        if len(parts) >= 10 and _is_float(parts[1]):
            qvec = np.array([float(v) for v in parts[1:5]], dtype=np.float64)
            tvec = np.array([float(v) for v in parts[5:8]], dtype=np.float64)
            images.append(
                {
                    "image_id": int(parts[0]),
                    "qvec": qvec,
                    "tvec": tvec,
                    "R": qvec_to_rotmat(qvec),
                    "camera_id": int(parts[8]),
                    "name": parts[9],
                }
            )
            index += 2
        else:
            index += 1
    return images


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
