"""Collision-free error artifact capture for CV/OCR debugging."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import cv2 as cv
import numpy as np

from gop3.config import ERRORS_DIR, Rect


def _sanitize_label(label: str) -> str:
    """Keep only filesystem-safe characters for directory/file naming."""
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    return sanitized or "unknown"


class ErrorRecorder:
    """Persists non-overwriting debug bundles whenever extraction or parsing fails.

    Each call creates a unique folder under:
        <base_dir>/<category>/<YYYY-MM-DD>/<YYYYMMDD_HHMMSS_ffffff>_<stage>_<id>/
    containing:
        - game_window.png: original cropped game window image at the moment of error
        - roi_crop.png: exact cropped ROI that failed
        - preprocessed.png: image actually fed into OCR (when available)
        - metadata.json: structured context (raw OCR text, ROI coords, exception, etc.)
    """

    def __init__(self, base_dir: Path = ERRORS_DIR) -> None:
        self.base_dir = Path(base_dir)

    def record(
        self,
        *,
        category: str,
        stage: str,
        game_window_image: Optional[np.ndarray] = None,
        roi_crop: Optional[np.ndarray] = None,
        preprocessed_image: Optional[np.ndarray] = None,
        roi_coords: Optional[Rect] = None,
        raw_text: Optional[str] = None,
        error: Optional[BaseException | str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save an error artifact bundle and return the created directory path."""
        now = datetime.now()
        date_dir = self.base_dir / _sanitize_label(category) / now.strftime("%Y-%m-%d")
        unique_id = uuid.uuid4().hex[:6]
        bundle_name = f"{now.strftime('%Y%m%d_%H%M%S_%f')}_{_sanitize_label(stage)}_{unique_id}"
        bundle_dir = date_dir / bundle_name
        bundle_dir.mkdir(parents=True, exist_ok=True)

        saved_files: Dict[str, str] = {}
        artifacts = {
            "game_window.png": game_window_image,
            "roi_crop.png": roi_crop,
            "preprocessed.png": preprocessed_image,
        }
        for filename, img in artifacts.items():
            if img is not None and img.size > 0:
                target_path = bundle_dir / filename
                cv.imwrite(str(target_path), img)
                saved_files[filename] = str(target_path)

        metadata = {
            "timestamp": now.isoformat(timespec="milliseconds"),
            "category": category,
            "stage": stage,
            "roi_coords": [list(p) for p in roi_coords] if roi_coords else None,
            "raw_text": raw_text,
            "error": repr(error) if isinstance(error, BaseException) else error,
            "files": saved_files,
            "extra": extra or {},
        }
        metadata_path = bundle_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        return bundle_dir
