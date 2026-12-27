"""Best-effort upload of a generated report/comparison HTML to the cloud backend
(Fly). No-op if CLOUD_API_URL / API_TOKEN aren't set in .env, so local-only runs
keep working unchanged.
"""
import os
import json
import urllib.request
from pathlib import Path

import config  # noqa: F401 — importing loads .env into os.environ

CLOUD_URL = os.environ.get("CLOUD_API_URL", "").rstrip("/")
API_TOKEN = os.environ.get("API_TOKEN", "")


def cloud_upload(path) -> bool:
    if not CLOUD_URL or not API_TOKEN:
        return False
    p = Path(path)
    try:
        body = json.dumps({
            "name": p.name,
            "html": p.read_text(encoding="utf-8", errors="replace"),
        }).encode()
        req = urllib.request.Request(
            f"{CLOUD_URL}/reports/upload", data=body, method="POST",
            headers={"Authorization": f"Bearer {API_TOKEN}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30):
            return True
    except Exception as e:
        print(f"  cloud upload failed: {e}")
        return False
