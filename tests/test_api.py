import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from recon3d.alerts import dispatch_alert, read_recent_alerts
from recon3d.api import app
from recon3d.defects import plate_cloud
from recon3d.plyio import write_ply
from recon3d.savings import estimate_cost


def test_alert_log_always_records(tmp_path, monkeypatch):
    monkeypatch.delenv("INSPECT_WEBHOOK_URL", raising=False)
    path = tmp_path / "alerts.jsonl"
    result = dispatch_alert({"part": "plate", "fraction_out": 0.2}, log_path=path)
    assert "log" in result["channels"]
    rows = read_recent_alerts(path)
    assert rows[0]["event"]["part"] == "plate"


def test_savings_is_marked_not_a_measurement(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps({"measured_seconds": {"reconstruct_s": 12.5, "inspect_s": 1.2}}),
        encoding="utf-8",
    )
    estimate = estimate_cost(
        summary_path=summary,
        parts_per_shift=10,
        shifts_per_year=200,
        manual_minutes_per_part=15,
        wage_usd_per_hour=30,
    )
    assert estimate["not_a_measurement"] is True
    assert "not a measurement" in estimate["disclaimer"].lower()
    assert estimate["measured"]["reconstruct_s"] == 12.5


def test_savings_rejects_a_rate_above_one(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"measured_seconds": {"reconstruct_s": 1, "inspect_s": 1}}), encoding="utf-8")
    with pytest.raises(ValueError):
        estimate_cost(
            summary_path=summary,
            parts_per_shift=1,
            shifts_per_year=1,
            manual_minutes_per_part=1,
            wage_usd_per_hour=1,
            assumed_alert_rate=1.5,
        )


def test_health_and_inspect_and_savings(tmp_path, monkeypatch):
    monkeypatch.setenv("INSPECT_ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps({"measured_seconds": {"reconstruct_s": 8.0, "inspect_s": 0.8, "reconstruct_note": "test"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("RECON_SUMMARY", str(summary))
    reference, _faces = plate_cloud(spacing=2.5)
    scan = reference + np.array([3.0, -2.0, 1.0])
    scan[0:30, 2] += 5.0
    ref_path = tmp_path / "ref.ply"
    scan_path = tmp_path / "scan.ply"
    write_ply(ref_path, reference)
    write_ply(scan_path, scan)
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    with ref_path.open("rb") as ref_handle, scan_path.open("rb") as scan_handle:
        response = client.post(
            "/inspect",
            files={"scan": ("scan.ply", scan_handle, "application/octet-stream"), "reference": ("ref.ply", ref_handle, "application/octet-stream")},
            data={"tolerance": "1.0", "max_fraction": "0.01"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n_points"] == len(scan)
    assert "fraction_out" in body
    savings = client.get("/savings").json()
    assert savings["not_a_measurement"] is True
    assert savings["measured"]["reconstruct_s"] == 8.0


def test_reconstruct_zip_returns_a_ply(tmp_path):
    import cv2

    from recon3d.synthetic import look_at, make_texture, render_box

    width, height = 96, 72
    k_matrix = np.array([[140.0, 0, width / 2], [0, 140.0, height / 2], [0, 0, 1]])
    textures = [make_texture(80, 80, seed=7 + i) for i in range(6)]
    bmin = np.array([-0.3, -0.2, 1.1])
    bmax = np.array([0.3, 0.2, 1.6])
    target = (bmin + bmax) / 2
    eyes = np.array([[0.0, 0.0, 0.2], [0.4, 0.05, 0.35], [-0.35, 0.0, 0.4]])
    import io
    import zipfile

    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as archive:
        for index, eye in enumerate(eyes):
            rotation, translation = look_at(eye, target)
            image = render_box(k_matrix, rotation, translation, textures, bmin, bmax, width, height)
            ok, encoded = cv2.imencode(".png", image)
            assert ok
            archive.writestr(f"view{index}.png", encoded.tobytes())
    client = TestClient(app)
    response = client.post(
        "/reconstruct",
        files={"images": ("views.zip", blob.getvalue(), "application/zip")},
        data={"focal_px": "140"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n_images"] == 3
    assert "ply_base64" in body
    assert body["n_registered"] >= 2
