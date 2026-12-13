"""Point-cloud renders, depth panels, and result charts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from recon3d.geom import camera_center


def turntable_frames(
    points: np.ndarray,
    colors: np.ndarray,
    n_frames: int = 36,
    size: tuple[int, int] = (720, 540),
    elev_deg: float = 18.0,
    background: tuple[int, int, int] = (14, 16, 22),
    point_radius: int = 1,
) -> list[np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.uint8)
    if len(points) == 0:
        image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        image[:] = background
        return [image for _ in range(n_frames)]
    center = points.mean(axis=0)
    centered = points - center
    radius = float(np.percentile(np.linalg.norm(centered, axis=1), 95))
    radius = max(radius, 1e-3)
    frames = []
    for index in range(n_frames):
        azimuth = 2.0 * np.pi * index / n_frames
        frames.append(
            _splat(centered, colors, azimuth, np.deg2rad(elev_deg), radius, size, background, point_radius)
        )
    return frames


def write_gif(frames: list[np.ndarray], path: Path, duration_ms: int = 70) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(frame, mode="RGB") for frame in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def write_mp4(frames: list[np.ndarray], path: Path, fps: int = 12) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}_frames"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        for index, frame in enumerate(frames):
            Image.fromarray(frame, mode="RGB").save(tmp / f"{index:04d}.png")
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(tmp / "%04d.png"),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        result = subprocess.run(command, check=False, capture_output=True)
        return result.returncode == 0 and path.is_file()
    finally:
        for image in tmp.glob("*.png"):
            image.unlink()
        tmp.rmdir()


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth)
    image = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return image
    values = depth[valid]
    lo, hi = np.percentile(values, [5, 95])
    if hi <= lo:
        hi = lo + 1.0
    normalized = np.clip((depth - lo) / (hi - lo), 0, 1)
    # Near is bright amber, far is blue-black. Invalid stays black.
    color = np.zeros((*depth.shape, 3), dtype=np.float64)
    color[..., 0] = 30 + 210 * (1.0 - normalized)
    color[..., 1] = 40 + 140 * np.sin(np.clip(normalized, 0, 1) * np.pi)
    color[..., 2] = 40 + 180 * normalized
    image[valid] = np.clip(color[valid], 0, 255).astype(np.uint8)
    return image


def colorize_signed(values: np.ndarray, limit: float) -> np.ndarray:
    """Blue-white-red around zero. `limit` is the absolute value that saturates."""
    limit = max(float(limit), 1e-9)
    t = np.clip(values / limit, -1.0, 1.0)
    color = np.zeros((len(values), 3), dtype=np.float64)
    # Negative (dent): blue. Positive (bump): red. Zero: off-white.
    color[:, 0] = 235 + 20 * np.clip(t, 0, 1) - 180 * np.clip(-t, 0, 1)
    color[:, 1] = 235 - 160 * np.abs(t)
    color[:, 2] = 235 + 20 * np.clip(-t, 0, 1) - 180 * np.clip(t, 0, 1)
    return np.clip(color, 0, 255).astype(np.uint8)


def side_by_side(image_bgr: np.ndarray, depth: np.ndarray, recon_bgr: np.ndarray | None, path: Path) -> None:
    rgb = image_bgr[:, :, ::-1]
    depth_rgb = colorize_depth(depth)
    if depth_rgb.shape[:2] != rgb.shape[:2]:
        depth_rgb = np.array(Image.fromarray(depth_rgb).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST))
    panels = [rgb, depth_rgb]
    if recon_bgr is not None:
        panels.append(recon_bgr[:, :, ::-1] if recon_bgr.shape[2] == 3 else recon_bgr)
    sep = np.full((rgb.shape[0], 6, 3), 20, dtype=np.uint8)
    canvas = panels[0]
    for panel in panels[1:]:
        if panel.shape[0] != canvas.shape[0]:
            panel = np.array(Image.fromarray(panel).resize((panel.shape[1], canvas.shape[0])))
        canvas = np.concatenate([canvas, sep, panel], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(path)


def bar_chart(labels: list[str], series: dict[str, list[float]], ylabel: str, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=140)
    fig.patch.set_facecolor("#fafaf9")
    ax.set_facecolor("#fafaf9")
    x = np.arange(len(labels))
    width = 0.8 / max(len(series), 1)
    palette = ["#0f6e6e", "#b45309", "#1d4ed8", "#7f1d1d"]
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        ax.bar(x + offset, values, width=width * 0.92, label=name, color=palette[index % len(palette)])
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def line_chart(xs: list[float], series: dict[str, list[float]], xlabel: str, ylabel: str, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=140)
    fig.patch.set_facecolor("#fafaf9")
    ax.set_facecolor("#fafaf9")
    palette = ["#0f6e6e", "#b45309", "#1d4ed8", "#7f1d1d", "#44403c"]
    for index, (name, values) in enumerate(series.items()):
        ax.plot(xs, values, marker="o", label=name, color=palette[index % len(palette)], linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def architecture_png(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.8), dpi=140)
    fig.patch.set_facecolor("#f7f5f2")
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 48)
    ax.axis("off")
    boxes = [
        (2, 28, 16, 12, "Images"),
        (22, 34, 18, 10, "SIFT or AKAZE"),
        (22, 18, 18, 10, "Known rig poses"),
        (44, 34, 20, 10, "Incremental SfM"),
        (44, 18, 20, 10, "Depth Anything"),
        (68, 34, 20, 10, "Plane-sweep MVS"),
        (68, 18, 20, 10, "Tile scale-shift"),
        (92, 26, 18, 12, "Laser compare"),
        (44, 2, 44, 10, "RANSAC + ICP  ·  deviation  ·  tolerance alert"),
    ]
    for x, y, w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor="#123c3c", edgecolor="none")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _splat(centered, colors, azimuth, elevation, radius, size, background, point_radius):
    width, height = size
    cos_a, sin_a = np.cos(azimuth), np.sin(azimuth)
    # Yaw around z, then pitch.
    x = centered[:, 0] * cos_a - centered[:, 1] * sin_a
    y = centered[:, 0] * sin_a + centered[:, 1] * cos_a
    z = centered[:, 2]
    cos_e, sin_e = np.cos(elevation), np.sin(elevation)
    y2 = y * cos_e - z * sin_e
    z2 = y * sin_e + z * cos_e
    # Camera looks along +y2 from far away. Image x is x, image y is z2.
    scale = 0.42 * min(width, height) / radius
    px = (width * 0.5 + x * scale).astype(np.int32)
    py = (height * 0.58 - z2 * scale).astype(np.int32)
    shade = 0.72 + 0.28 * np.clip(z2 / radius, -1, 1)
    shaded = np.clip(colors.astype(np.float64) * shade[:, None], 0, 255).astype(np.uint8)
    inside = (px >= point_radius) & (py >= point_radius) & (px < width - point_radius) & (py < height - point_radius)
    px, py, shaded, depth = px[inside], py[inside], shaded[inside], y2[inside]
    # Far points are drawn first. NumPy keeps the last write, so near points win.
    order = np.argsort(depth)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = np.asarray(background, dtype=np.uint8)
    for dx in range(-point_radius, point_radius + 1):
        for dy in range(-point_radius, point_radius + 1):
            image[py[order] + dy, px[order] + dx] = shaded[order]
    return image


def look_distance(points: np.ndarray) -> float:
    center = points.mean(axis=0)
    return float(np.linalg.norm(camera_center(np.eye(3), np.zeros(3)) - center))
