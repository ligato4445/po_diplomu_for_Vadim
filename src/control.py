from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import cv2
import requests


def setup_logging(log_file: str | Path, level: str = "INFO") -> None:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def save_diagnostic_image(path: str | Path, image) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def save_metrics_json(path: str | Path, payload: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def send_pause_command(cfg: Dict[str, Any]) -> None:
    pause_cfg = cfg["integration"]["pause"]
    mode = pause_cfg["mode"].lower()

    if mode == "octoprint":
        # OctoPrint command API reference:
        # POST /api/job {"command":"pause","action":"pause"}
        url = pause_cfg["octoprint_url"].rstrip("/") + "/api/job"
        headers = {"X-Api-Key": pause_cfg["octoprint_api_key"]}
        payload = {"command": "pause", "action": "pause"}
        r = requests.post(url, headers=headers, json=payload, timeout=5)
        r.raise_for_status()
        return

    if mode == "klipper":
        # Klipper/Moonraker example endpoint.
        # POST /printer/gcode/script {"script":"PAUSE"}
        url = pause_cfg["moonraker_url"].rstrip("/") + "/printer/gcode/script"
        payload = {"script": pause_cfg.get("klipper_pause_gcode", "PAUSE")}
        r = requests.post(url, json=payload, timeout=5)
        r.raise_for_status()
        return

    if mode == "file":
        # Deterministic fallback: write pause G-code command to a watched file.
        out = Path(pause_cfg["pause_file_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(pause_cfg.get("pause_gcode", "M0"), encoding="utf-8")
        return

    raise ValueError(f"Unsupported pause mode: {mode}")
