"""Known-pose plane sweep and incremental SfM on a textured plane."""

import numpy as np

from recon3d.mvs import plane_sweep
from recon3d.seed import seed_everything
from recon3d.sfm import (
    detect_features,
    feature_norm,
    match_pairs,
    neighbor_pairs,
    reconstruct,
    verify_matches,
)
from recon3d.synthetic import look_at, make_texture, render_box, render_plane


def _scene():
    seed_everything(0)
    width, height = 200, 150
    k_matrix = np.array([[220.0, 0.0, width / 2], [0.0, 220.0, height / 2], [0.0, 0.0, 1.0]])
    texture = make_texture(240, 180, seed=1)
    centers = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.12, 0.00, 0.00],
            [-0.10, 0.04, 0.00],
            [0.05, -0.08, 0.02],
        ]
    )
    images = []
    rotations = []
    translations = []
    for center in centers:
        rotation = np.eye(3)
        translation = -center
        image = render_plane(
            k_matrix,
            rotation,
            translation,
            texture,
            plane_z=2.0,
            x_min=-0.7,
            x_max=0.7,
            y_min=-0.5,
            y_max=0.5,
            width=width,
            height=height,
        )
        images.append(image)
        rotations.append(rotation)
        translations.append(translation)
    return images, rotations, translations, [k_matrix] * len(images)


def test_plane_sweep_recovers_the_plane_depth():
    images, rotations, translations, k_matrices = _scene()
    # Sparse anchors sit on the true plane so the depth search is the right interval.
    sparse = np.array([[x, y, 2.0] for x in np.linspace(-0.4, 0.4, 5) for y in np.linspace(-0.3, 0.3, 4)])
    result = plane_sweep(
        images,
        rotations,
        translations,
        k_matrices,
        sparse,
        n_depths=24,
        n_neighbors=2,
        window=5,
        min_ncc=0.2,
        stride=3,
        voxel=0.01,
    )
    assert result["n_points"] > 15
    depth = result["points"][:, 2]
    assert abs(float(np.median(depth)) - 2.0) < 0.08


def _box_scene():
    seed_everything(1)
    width, height = 220, 160
    k_matrix = np.array([[260.0, 0.0, width / 2.0], [0.0, 260.0, height / 2.0], [0.0, 0.0, 1.0]])
    textures = [make_texture(160, 160, seed=10 + i) for i in range(6)]
    bmin = np.array([-0.45, -0.32, 1.15])
    bmax = np.array([0.45, 0.32, 1.85])
    target = (bmin + bmax) / 2.0
    eyes = np.array(
        [
            [0.00, 0.00, 0.15],
            [0.85, 0.05, 0.35],
            [-0.75, -0.08, 0.40],
            [0.15, 0.55, 0.30],
        ]
    )
    images, rotations, translations = [], [], []
    for eye in eyes:
        rotation, translation = look_at(eye, target)
        images.append(render_box(k_matrix, rotation, translation, textures, bmin, bmax, width, height))
        rotations.append(rotation)
        translations.append(translation)
    return images, rotations, translations, [k_matrix.copy() for _ in eyes]


def test_sfm_registers_a_box():
    images, _rotations, _translations, k_matrices = _box_scene()
    keypoints, descriptors = detect_features(images, "sift", max_keypoints=2000)
    pairs = neighbor_pairs(len(images))
    raw = match_pairs(descriptors, pairs, feature_norm("sift"))
    verified = verify_matches(keypoints, k_matrices, raw, min_inliers=20)
    model = reconstruct(keypoints, k_matrices, verified, min_correspondences=12)
    assert model["n_registered"] >= 3
    assert model["n_points"] > 40
    assert model["reproj_median_px"] is not None
    assert model["reproj_median_px"] < 2.0
