"""Streamlit desk for the published inspection numbers.

The tables are read from results/. The calculator is labeled as not a measurement.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from recon3d.alerts import read_recent_alerts
from recon3d.savings import DISCLAIMER, estimate_cost

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.json"
ASSETS = ROOT / "assets"


def _load():
    if not SUMMARY.is_file():
        return None
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="3D inspection desk", layout="wide")
    st.title("3D inspection desk")
    st.caption("Numbers are the JSON files in results/. They are not live factory data.")
    summary = _load()
    if summary is None:
        st.warning("results/summary.json is missing. Run the evaluation first.")
        return
    measured = summary.get("measured_seconds", {})
    cols = st.columns(3)
    cols[0].metric("Reconstruct (s)", f"{measured.get('reconstruct_s')}")
    cols[1].metric("Inspect (s)", f"{measured.get('inspect_s')}")
    box = summary.get("synthetic_box", {})
    cols[2].metric("Synthetic box Chamfer (mm)", f"{box.get('chamfer_mm')}")
    st.markdown(measured.get("reconstruct_note", ""))
    rows = summary.get("rows", [])
    if rows:
        table = []
        for row in rows:
            metrics = row.get("metrics") or {}
            table.append(
                {
                    "id": row.get("id"),
                    "scene": row.get("scene"),
                    "poses": row.get("poses"),
                    "method": row.get("method"),
                    "views": row.get("n_views"),
                    "width": row.get("width"),
                    "points": row.get("n_points"),
                    "acc_median_mm": metrics.get("accuracy_median"),
                    "comp_median_mm": metrics.get("completeness_median"),
                    "chamfer_mm": metrics.get("chamfer"),
                    "seconds": None if not row.get("timings") else row["timings"].get("total_s"),
                }
            )
        st.subheader("Reconstruction runs")
        st.dataframe(table, use_container_width=True)
    inspection = summary.get("pipes_inspection")
    if inspection:
        st.subheader("Pipes cloud versus the laser")
        st.json(inspection["fraction_out"])
        st.caption(
            f"Median absolute deviation {inspection.get('median_abs_mm')} mm. "
            "An alert was written when this cloud was outside 50 mm."
        )
    for name in ("turntable.gif", "heatmap.gif", "pipes_sweep.png", "defect_detection.png", "views_ablation.png"):
        path = ASSETS / name
        if path.is_file():
            st.image(str(path), caption=name)
    st.subheader("Alerts")
    alerts = read_recent_alerts()
    if alerts:
        st.dataframe(alerts, use_container_width=True)
    else:
        st.write("No alert log yet.")
    st.subheader("Time calculator")
    st.warning(DISCLAIMER)
    parts = st.number_input("Parts per shift", min_value=0.0, value=40.0)
    shifts = st.number_input("Shifts per year", min_value=0.0, value=250.0)
    minutes = st.number_input("Manual minutes per part", min_value=0.0, value=20.0)
    wage = st.number_input("Wage, USD per hour", min_value=0.0, value=35.0)
    rate = st.slider("Assumed alert rate", 0.0, 1.0, 0.1)
    if st.button("Multiply"):
        try:
            estimate = estimate_cost(
                summary_path=SUMMARY,
                parts_per_shift=parts,
                shifts_per_year=shifts,
                manual_minutes_per_part=minutes,
                wage_usd_per_hour=wage,
                assumed_alert_rate=rate,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.write(
                f"Estimated labor USD per year: {estimate['estimated_labor_usd_per_year']:.0f}. "
                "That number is the product above, not a measurement."
            )


if __name__ == "__main__":
    main()
