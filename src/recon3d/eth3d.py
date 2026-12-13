"""Load an ETH3D undistorted scene and its laser ground truth."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from recon3d.colmap_io import read_cameras_txt, read_images_txt
from recon3d.geom import camera_center, scale_intrinsics, voxel_downsample
from recon3d.plyio import read_ply


def discover_scene(root: Path) -> dict:
    root = Path(root)
    calib_dirs = sorted(root.glob("*calibration_undistorted"))
    if not calib_dirs:
        raise FileNotFoundError(f"no calibration directory under {root}")
    calib = calib_dirs[0]
    scan_dirs = sorted(root.glob("*scan_eval"))
    if not scan_dirs:
        raise FileNotFoundError(f"no scan_eval directory under {root}")
    return {"root": root, "calib": calib, "scan": scan_dirs[0]}


def load_views(root: Path) -> list[dict]:
    """Every calibrated image, full resolution not loaded yet. Poses are world-to-camera."""
    found = discover_scene(root)
    cameras = read_cameras_txt(found["calib"] / "cameras.txt")
    images = read_images_txt(found["calib"] / "images.txt")
    views = []
    for image in images:
        camera = cameras[image["camera_id"]]
        path = _resolve_image(found["root"], image["name"])
        if path is None:
            continue
        views.append(
            {
                "name": image["name"],
                "path": path,
                "camera_id": image["camera_id"],
                "width": camera["width"],
                "height": camera["height"],
                "K_full": camera["K"],
                "R": image["R"],
                "t": image["tvec"],
                "center": camera_center(image["R"], image["tvec"]),
                "stamp": Path(image["name"]).stem,
                "folder": str(Path(image["name"]).parent),
            }
        )
    return views


def select_trajectory(views: list[dict], n_views: int, folder: str | None = None) -> list[dict]:
    """Evenly sample one camera's trajectory. n_views is capped by how many frames exist.

    Nested counts share frames: a 10-view sample is every other frame of the 20-view
    sample, which is every other frame of the 40-view sample, when those counts exist.
    The caller asks for one count at a time; use `select_nested` to share frames.
    """
    chosen_folder = folder or _widest_folder(views)
    sequence = [view for view in views if view["folder"] == chosen_folder]
    sequence.sort(key=lambda view: view["stamp"])
    if not sequence:
        raise ValueError(f"no views in folder {chosen_folder}")
    count = min(n_views, len(sequence))
    indices = _even_indices(len(sequence), count)
    return [sequence[i] for i in indices]


def select_nested(views: list[dict], counts: list[int], folder: str | None = None) -> dict[int, list[dict]]:
    """Largest count is an even sample. Smaller counts take evenly spaced subsets of it."""
    largest = max(counts)
    full = select_trajectory(views, largest, folder=folder)
    out = {largest: full}
    for count in counts:
        if count == largest:
            continue
        if count >= len(full):
            out[count] = list(full)
            continue
        indices = _even_indices(len(full), count)
        out[count] = [full[i] for i in indices]
    return out


def load_images(views: list[dict], max_width: int) -> list[dict]:
    """Read each view and scale it so the long edge is at most max_width. K is scaled with it."""
    loaded = []
    for view in views:
        bgr = cv2.imread(str(view["path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(view["path"])
        height, width = bgr.shape[:2]
        scale = min(1.0, max_width / max(width, height))
        if scale < 1.0:
            new_w = max(8, int(round(width * scale)))
            new_h = max(8, int(round(height * scale)))
            bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = width, height
        k_matrix = scale_intrinsics(view["K_full"], (view["width"], view["height"]), (new_w, new_h))
        # The file's pixel size can differ by a pixel from the calibration header.
        # Scale from the header size, which is what K was estimated on.
        item = dict(view)
        item["image"] = bgr
        item["K"] = k_matrix
        item["size"] = (new_w, new_h)
        loaded.append(item)
    return loaded


def observed_surface(points: np.ndarray, views: list[dict], long_edge: int = 360) -> np.ndarray:
    """Nearest laser point along each pixel ray, so the background behind a surface is dropped.

    This is not the official ETH3D occlusion mask. It is a z-buffer of the laser cloud
    in the calibrated cameras.
    """
    from recon3d.geom import project_points

    if len(points) == 0 or not views:
        return np.zeros((0, 3))
    chosen: list[np.ndarray] = []
    for view in views:
        pixels, depth = project_points(points, view["R"], view["t"], view["K_full"])
        scale = min(1.0, long_edge / max(view["width"], view["height"]))
        grid_w = max(1, int(round(view["width"] * scale)))
        grid_h = max(1, int(round(view["height"] * scale)))
        finite = np.isfinite(pixels[:, 0]) & np.isfinite(pixels[:, 1]) & np.isfinite(depth)
        uf = pixels[:, 0] * scale
        vf = pixels[:, 1] * scale
        inside = finite & (depth > 0.05) & (uf >= 0) & (uf < grid_w) & (vf >= 0) & (vf < grid_h)
        ui = np.zeros(len(points), dtype=np.int32)
        vi = np.zeros(len(points), dtype=np.int32)
        ui[inside] = np.floor(uf[inside]).astype(np.int32)
        vi[inside] = np.floor(vf[inside]).astype(np.int32)
        if not np.any(inside):
            continue
        order = np.argsort(depth[inside], kind="mergesort")
        ids = np.flatnonzero(inside)[order]
        keys = vi[ids] * grid_w + ui[ids]
        _unique, first = np.unique(keys, return_index=True)
        chosen.append(points[ids[first]])
    if not chosen:
        return np.zeros((0, 3))
    stacked = np.concatenate(chosen, axis=0)
    # Duplicate hits across views.
    return stacked


def visible_mask(points: np.ndarray, views: list[dict]) -> np.ndarray:
    """Points that project inside at least one calibrated image. Occlusion is not tested."""
    from recon3d.geom import project_points

    mask = np.zeros(len(points), dtype=bool)
    for view in views:
        pixels, depth = project_points(points, view["R"], view["t"], view["K_full"])
        width = view["width"]
        height = view["height"]
        mask |= (
            (depth > 0.05)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
    return mask


def load_ground_truth(root: Path, voxel: float) -> np.ndarray:
    """Laser points in the camera frame, after the Meshlab alignment, voxel-averaged."""
    found = discover_scene(root)
    matrices = _read_mlp(found["scan"] / "scan_alignment.mlp")
    chunks = []
    for ply_path in sorted(found["scan"].glob("*.ply")):
        cloud = read_ply(ply_path)
        points = cloud["points"]
        matrix = matrices.get(ply_path.name)
        if matrix is not None:
            hom = np.concatenate([points, np.ones((len(points), 1))], axis=1)
            points = (matrix @ hom.T).T[:, :3]
        chunks.append(points)
    if not chunks:
        raise FileNotFoundError(f"no ply in {found['scan']}")
    merged = np.concatenate(chunks, axis=0)
    down, _colors, _extra = voxel_downsample(merged, voxel)
    return down


def _widest_folder(views: list[dict]) -> str:
    """Folder whose camera has the largest horizontal field of view."""
    best_folder = views[0]["folder"]
    best_fov = -1.0
    seen = set()
    for view in views:
        if view["folder"] in seen:
            continue
        seen.add(view["folder"])
        fx = float(view["K_full"][0, 0])
        fov = view["width"] / fx
        if fov > best_fov:
            best_fov = fov
            best_folder = view["folder"]
    return best_folder


def _even_indices(length: int, count: int) -> list[int]:
    if count >= length:
        return list(range(length))
    if count <= 1:
        return [length // 2]
    return [int(round(i * (length - 1) / (count - 1))) for i in range(count)]


def _resolve_image(root: Path, name: str) -> Path | None:
    candidates = [
        root / "images" / name,
        root / name,
        root / "images" / Path(name).name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _read_mlp(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    found = re.findall(
        r'filename="([^"]+)"[\s\S]*?<MLMatrix44>\s*([^<]+?)\s*</MLMatrix44>',
        text,
    )
    matrices = {}
    for name, body in found:
        nums = [float(token) for token in body.split()]
        if len(nums) != 16:
            continue
        matrices[Path(name).name] = np.array(nums, dtype=np.float64).reshape(4, 4)
    return matrices
