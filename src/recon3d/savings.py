"""Parametric inspection-time calculator.

The only measured inputs are wall-clock seconds from results/summary.json.
Wages, volume, and the manual procedure are numbers you type. The dollar
figure is their product. It is not a measured saving.
"""

from __future__ import annotations

import json
from pathlib import Path

DISCLAIMER = (
    "Parametric estimate, not a measurement. Machine seconds are the wall times "
    "in results/summary.json. Parts per shift, wages, and manual minutes are "
    "assumptions you type. Nothing here was observed in a factory."
)


def load_measured(summary_path: Path) -> dict:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    measured = payload.get("measured_seconds")
    if not measured:
        raise ValueError(f"{summary_path} has no measured_seconds")
    return {
        "source": str(summary_path),
        "reconstruct_s": float(measured["reconstruct_s"]),
        "inspect_s": float(measured["inspect_s"]),
        "reconstruct_note": measured.get("reconstruct_note", ""),
        "inspect_note": measured.get("inspect_note", ""),
    }


def estimate_cost(
    *,
    summary_path: Path,
    parts_per_shift: float,
    shifts_per_year: float,
    manual_minutes_per_part: float,
    wage_usd_per_hour: float,
    review_minutes_per_alert: float = 0.0,
    assumed_alert_rate: float = 0.0,
) -> dict:
    if parts_per_shift < 0 or shifts_per_year < 0:
        raise ValueError("volume cannot be negative")
    if manual_minutes_per_part < 0 or wage_usd_per_hour < 0 or review_minutes_per_alert < 0:
        raise ValueError("time and wage cannot be negative")
    if not 0.0 <= assumed_alert_rate <= 1.0:
        raise ValueError("assumed_alert_rate must be between 0 and 1")
    measured = load_measured(summary_path)
    machine_s = parts_per_shift * (measured["reconstruct_s"] + measured["inspect_s"])
    manual_s = parts_per_shift * manual_minutes_per_part * 60.0
    review_s = parts_per_shift * assumed_alert_rate * review_minutes_per_alert * 60.0
    saved_s = manual_s - machine_s - review_s
    saved_hours_year = saved_s * shifts_per_year / 3600.0
    return {
        "kind": "parametric_estimate",
        "not_a_measurement": True,
        "disclaimer": DISCLAIMER,
        "measured": measured,
        "assumptions": {
            "parts_per_shift": parts_per_shift,
            "shifts_per_year": shifts_per_year,
            "manual_minutes_per_part": manual_minutes_per_part,
            "wage_usd_per_hour": wage_usd_per_hour,
            "review_minutes_per_alert": review_minutes_per_alert,
            "assumed_alert_rate": assumed_alert_rate,
        },
        "machine_seconds_per_shift": machine_s,
        "manual_seconds_per_shift": manual_s,
        "review_seconds_per_shift": review_s,
        "estimated_seconds_saved_per_shift": saved_s,
        "estimated_hours_saved_per_year": saved_hours_year,
        "estimated_labor_usd_per_year": saved_hours_year * wage_usd_per_hour,
    }
