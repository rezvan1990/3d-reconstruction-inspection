import numpy as np
from scipy.spatial import cKDTree

from recon3d.defects import apply_defect, plate_cloud
from recon3d.geom import apply_rigid, rotation_angle_deg
from recon3d.inspect import cluster_mask, deviation_report
from recon3d.register import estimate_normals, global_register


def test_registration_recovers_a_tilted_plate():
    points, _faces = plate_cloud(spacing=2.0)
    angle = np.deg2rad(22.0)
    yaw = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    tilt = np.array([[1, 0, 0], [0, np.cos(0.2), -np.sin(0.2)], [0, np.sin(0.2), np.cos(0.2)]])
    rotation = tilt @ yaw
    translation = np.array([20.0, -10.0, 6.0])
    scan = apply_rigid(points, rotation, translation)
    scan = scan + np.random.default_rng(0).normal(0, 0.15, scan.shape)
    result = global_register(
        scan, points, voxel=2.5, feature_radius=8.0, inlier_thresh=5.0, iterations=250, seed=0
    )
    assert result["ok"]
    assert rotation_angle_deg(result["R"] @ rotation) < 1.0
    moved = apply_rigid(scan, result["R"], result["t"])
    distances, _idx = cKDTree(points).query(moved)
    assert float(np.median(distances)) < 1.0


def test_a_4mm_bump_is_out_of_a_1mm_tolerance():
    reference, _faces = plate_cloud(spacing=1.5)
    scan, _changed = apply_defect(reference, "bump", np.array([80.0, 50.0]), radius=10.0, depth=4.0)
    normals = estimate_normals(reference, k=12)
    report = deviation_report(scan, reference, normals, tolerance=1.0, cluster_voxel=2.0, min_cluster=8)
    assert report["n_clusters"] >= 1
    assert report["fraction_out"] > 0
    quiet = deviation_report(scan, reference, normals, tolerance=10.0, cluster_voxel=2.0, min_cluster=8)
    assert quiet["n_clusters"] == 0


def test_missing_patch_leaves_a_gap_cluster():
    reference, _faces = plate_cloud(spacing=1.5)
    scan, _changed = apply_defect(reference, "missing", np.array([80.0, 50.0]), radius=12.0, depth=0.0)
    from recon3d.inspect import reference_gaps

    gaps = reference_gaps(reference, scan)
    clusters = cluster_mask(reference, gaps > 2.0, voxel=2.0, min_points=8)
    assert clusters
    centroid = clusters[0].mean(axis=0)
    assert np.linalg.norm(centroid[:2] - np.array([80.0, 50.0])) < 16.0
