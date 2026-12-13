"""Log an out-of-tolerance part. A webhook is optional; the log line always is."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path


def alert_log_path() -> Path:
    return Path(os.environ.get("INSPECT_ALERT_LOG", "data/qc/alerts.jsonl"))


def dispatch_alert(event: dict, log_path: Path | None = None) -> dict:
    path = log_path or alert_log_path()
    channels = ["log"]
    errors: dict[str, str] = {}
    webhook = os.environ.get("INSPECT_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            body = json.dumps(event).encode("utf-8")
            request = urllib.request.Request(
                webhook,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "recon3d-inspect/0.1"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                response.read()
            channels.append("webhook")
        except Exception as exc:  # noqa: BLE001 — a dead webhook must not drop the log line
            errors["webhook"] = str(exc)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"event": event, "channels": channels, "errors": errors}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return {"channels": channels, "errors": errors, "log_path": str(path)}


def read_recent_alerts(log_path: Path | None = None, limit: int = 20) -> list[dict]:
    path = log_path or alert_log_path()
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows
