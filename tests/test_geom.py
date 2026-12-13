import numpy as np

from recon3d.geom import apply_sim3, rotation_angle_deg, umeyama, voxel_downsample
from recon3d.mvs import plane_homography
from recon3d.plyio import read_ply, write_ply


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(30, 3))
    rotation = umeyama(src, src)[1]
    assert rotation_angle_deg(rotation) < 1e-6
    angle = 0.4
    rot = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    scale = 2.5
    translation = np.array([1.0, -2.0, 0.5])
    dst = apply_sim3(src, scale, rot, translation)
    got_s, got_r, got_t = umeyama(src, dst, with_scale=True)
    assert abs(got_s - scale) < 1e-6
    assert rotation_angle_deg(got_r @ rot.T) < 1e-4
    assert np.linalg.norm(got_t - translation) < 1e-6


def test_voxel_downsample_averages_a_cell():
    points = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [5.0, 5.0, 5.0]])
    colors = np.array([[0, 0, 0], [10, 10, 10], [255, 0, 0]], dtype=np.uint8)
    centers, out_colors, _extra = voxel_downsample(points, voxel=1.0, colors=colors)
    assert len(centers) == 2
    assert out_colors is not None and len(out_colors) == 2


def test_ply_roundtrip(tmp_path):
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    colors = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    deviation = np.array([0.25, -0.5])
    path = tmp_path / "cloud.ply"
    write_ply(path, points, colors, deviation)
    loaded = read_ply(path)
    assert np.allclose(loaded["points"], points)
    assert np.array_equal(loaded["colors"], colors)
    assert np.allclose(loaded["deviation"], deviation)


def test_plane_homography_maps_a_plane_point():
    k_matrix = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    r_ref = np.eye(3)
    t_ref = np.zeros(3)
    angle = 0.05
    r_nbr = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    t_nbr = np.array([-0.2, 0.0, 0.0])
    depth = 2.0
    pixel = np.array([70.0, 55.0, 1.0])
    x_ref = depth * (np.linalg.inv(k_matrix) @ pixel)
    x_nbr = r_nbr @ r_ref.T @ x_ref + (t_nbr - r_nbr @ r_ref.T @ t_ref)
    projected = k_matrix @ x_nbr
    expected = projected[:2] / projected[2]
    homography = plane_homography(r_ref, t_ref, k_matrix, r_nbr, t_nbr, k_matrix, depth)
    mapped = homography @ pixel
    mapped = mapped[:2] / mapped[2]
    assert np.linalg.norm(mapped - expected) < 1e-6
