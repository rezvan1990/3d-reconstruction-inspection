"""A short synthetic reconstruction. Does not read ETH3D and does not touch results/."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from recon3d.geom import camera_center
from recon3d.pipeline import run_reconstruction
from recon3d.render import turntable_frames, write_gif
from recon3d.seed import seed_everything
from recon3d.synthetic import look_at, make_texture, render_box


def main() -> None:
    seed_everything(0)
    width, height = 180, 140
    k_matrix = np.array([[220.0, 0, width / 2], [0, 220.0, height / 2], [0, 0, 1]], dtype=np.float64)
    textures = [make_texture(140, 140, seed=3 + i) for i in range(6)]
    bmin = np.array([-0.35, -0.25, 1.15])
    bmax = np.array([0.35, 0.25, 1.70])
    target = (bmin + bmax) / 2.0
    eyes = np.array([[0.0, 0.0, 0.2], [0.55, 0.05, 0.35], [-0.5, 0.0, 0.4], [0.1, 0.4, 0.3]])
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
        max_keypoints=1200,
        n_depths=24,
        voxel=0.006,
        stride=2,
    )
    out = Path("outputs/demo")
    out.mkdir(parents=True, exist_ok=True)
    colors = result["colors"]
    if colors is None or len(result["points"]) == 0:
        print("demo produced no points")
        return
    frames = turntable_frames(result["points"], colors, n_frames=24, size=(480, 360), point_radius=2)
    gif = out / "turntable.gif"
    write_gif(frames, gif, duration_ms=80)
    print(f"views {len(images)} points {len(result['points'])} seconds {result['timings']['total_s']:.2f}")
    print(f"wrote {gif}")
    print(f"camera centers span {np.linalg.norm(camera_center(rotations[1], translations[1])):.3f} m from the origin")


if __name__ == "__main__":
    main()
