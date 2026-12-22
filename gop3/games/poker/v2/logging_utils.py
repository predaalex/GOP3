"""Structured debug logging, OCR/button/click diagnostics, and annotated failure screenshot capture."""

from __future__ import annotations

import json
import logging
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from gop3.config import ERRORS_DIR, PROJECT_ROOT, Point, Rect
from gop3.core.errors import ErrorRecorder

LOGS_V2_DIR: Path = PROJECT_ROOT / "logs" / "poker_v2"

ColorBGR = Tuple[int, int, int]
COLOR_OK: ColorBGR = (60, 220, 60)
COLOR_WARN: ColorBGR = (0, 200, 255)
COLOR_FAIL: ColorBGR = (40, 40, 240)
COLOR_INFO: ColorBGR = (255, 200, 50)


@dataclass(frozen=True)
class ROIAnnotation:
    """Visual bounding-box annotation drawn onto `annotated_window.png`."""

    label: str
    coords: Rect
    text: str = ""
    color: ColorBGR = COLOR_OK
    label_position: str = "above"


def annotate_game_window(
    game_window_image: np.ndarray,
    annotations: Sequence[ROIAnnotation] = (),
    points: Sequence[Tuple[str, Point, ColorBGR]] = (),
) -> np.ndarray:
    """Return a BGR copy of `game_window_image` overlaid with ROI boxes, OCR text, and click crosshairs."""
    if game_window_image.ndim == 2:
        canvas = cv.cvtColor(game_window_image, cv.COLOR_GRAY2BGR)
    elif game_window_image.shape[2] == 4:
        canvas = cv.cvtColor(game_window_image, cv.COLOR_BGRA2BGR)
    else:
        canvas = game_window_image.copy()

    h, w = canvas.shape[:2]

    for ann in annotations:
        (x1, y1), (x2, y2) = ann.coords
        cx1, cy1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
        cx2, cy2 = max(0, min(w - 1, int(x2))), max(0, min(h - 1, int(y2)))
        cv.rectangle(canvas, (cx1, cy1), (cx2, cy2), ann.color, 2)

        caption = f"{ann.label}: {ann.text}" if ann.text else ann.label
        (tw, th), _ = cv.getTextSize(caption, cv.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        if ann.label_position == "below":
            ty = min(h - 4, cy2 + th + 6) if cy2 + th + 10 <= h else max(th + 4, cy1 - 6)
        else:
            ty = cy1 - 6 if cy1 >= th + 10 else min(h - 4, cy2 + th + 6)
        cv.rectangle(
            canvas,
            (cx1, max(0, ty - th - 3)),
            (min(w - 1, cx1 + tw + 6), min(h - 1, ty + 3)),
            (20, 20, 20),
            -1,
        )
        cv.putText(
            canvas,
            caption,
            (cx1 + 3, ty),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            ann.color,
            1,
            cv.LINE_AA,
        )

    for label, pt, color in points:
        px = max(0, min(w - 1, int(pt[0])))
        py = max(0, min(h - 1, int(pt[1])))
        cv.drawMarker(canvas, (px, py), color, markerType=cv.MARKER_CROSS, markerSize=18, thickness=2)
        cv.circle(canvas, (px, py), 10, color, 2)
        cv.putText(
            canvas,
            f"{label} ({px},{py})",
            (min(w - 120, px + 12), max(16, py - 8)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv.LINE_AA,
        )

    return canvas


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars, tuples, Paths, and enums into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "value") and not isinstance(value, type):
        return _json_safe(getattr(value, "value"))
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return repr(value)


class FailureCapture:
    """Preserves collision-free ErrorRecorder bundles plus an annotated full-window overlay on any failure."""

    def __init__(
        self,
        recorder: Optional[ErrorRecorder] = None,
        base_dir: Path = ERRORS_DIR,
        category: str = "poker_v2",
        logger: Optional["PokerV2Logger"] = None,
    ) -> None:
        self.recorder = recorder or ErrorRecorder(base_dir=base_dir)
        self.category = category
        self.logger = logger

    def capture(
        self,
        *,
        stage: str,
        error: BaseException | str,
        game_window_image: Optional[np.ndarray] = None,
        roi_crop: Optional[np.ndarray] = None,
        preprocessed_image: Optional[np.ndarray] = None,
        roi_coords: Optional[Rect] = None,
        raw_text: Optional[str] = None,
        annotations: Sequence[ROIAnnotation] = (),
        points: Sequence[Tuple[str, Point, ColorBGR]] = (),
        extra_images: Optional[Dict[str, np.ndarray]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Write a complete debug bundle (screenshots + metadata.json) and log its location."""
        payload: Dict[str, Any] = dict(extra or {})
        if isinstance(error, BaseException):
            payload.setdefault(
                "traceback",
                "".join(traceback.format_exception(type(error), error, error.__traceback__)),
            )

        safe_payload = _json_safe(payload)
        bundle_dir = self.recorder.record(
            category=self.category,
            stage=stage,
            game_window_image=game_window_image,
            roi_crop=roi_crop,
            preprocessed_image=preprocessed_image,
            roi_coords=roi_coords,
            raw_text=raw_text,
            error=error,
            extra=safe_payload,
        )

        added_files: Dict[str, str] = {}
        if game_window_image is not None and game_window_image.size > 0:
            auto_anns = list(annotations)
            if roi_coords is not None and not any(a.coords == roi_coords for a in auto_anns):
                auto_anns.append(
                    ROIAnnotation(
                        label=f"FAIL:{stage}",
                        coords=roi_coords,
                        text=raw_text or "",
                        color=COLOR_FAIL,
                    )
                )
            if auto_anns or points:
                annotated = annotate_game_window(game_window_image, annotations=auto_anns, points=points)
                ann_path = bundle_dir / "annotated_window.png"
                cv.imwrite(str(ann_path), annotated)
                added_files["annotated_window.png"] = str(ann_path)

        if extra_images:
            for fname, img in extra_images.items():
                if img is not None and img.size > 0:
                    safe_name = fname if fname.lower().endswith(".png") else f"{fname}.png"
                    target = bundle_dir / safe_name
                    cv.imwrite(str(target), img)
                    added_files[safe_name] = str(target)

        if added_files:
            meta_path = bundle_dir / "metadata.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta.setdefault("files", {}).update(added_files)
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        if self.logger is not None:
            self.logger.warning(
                f"Saved failure bundle for stage={stage!r}",
                stage=stage,
                error=str(error),
                bundle_dir=str(bundle_dir),
            )
        return bundle_dir


class PokerV2Logger:
    """Structured dual-sink logger (human-readable .log/console + machine-readable .jsonl) for Poker v2."""

    def __init__(
        self,
        log_dir: Path = LOGS_V2_DIR,
        debug: bool = False,
        console: bool = True,
        session_tag: Optional[str] = None,
    ) -> None:
        self.debug_enabled = debug
        now = datetime.now()
        day_dir = Path(log_dir) / now.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)

        uid = uuid.uuid4().hex[:6]
        tag = f"_{session_tag}" if session_tag else ""
        stamp = f"{now.strftime('%H%M%S')}{tag}_{uid}"
        self.session_id = stamp
        self.log_file_path = day_dir / f"session_{stamp}.log"
        self.jsonl_file_path = day_dir / f"decisions_{stamp}.jsonl"

        self._logger = logging.getLogger(f"gop3.poker.v2.{stamp}")
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False
        self._handlers: List[logging.Handler] = []

        formatter = logging.Formatter(
            fmt="%(asctime)s.%(msecs)03d [%(levelname)-5s] %(message)s",
            datefmt="%H:%M:%S",
        )

        file_handler = logging.FileHandler(self.log_file_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        self._logger.addHandler(file_handler)
        self._handlers.append(file_handler)

        if console:
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.DEBUG if debug else logging.INFO)
            stream_handler.setFormatter(formatter)
            self._logger.addHandler(stream_handler)
            self._handlers.append(stream_handler)

    @staticmethod
    def _format_kv(kv: Dict[str, Any]) -> str:
        if not kv:
            return ""
        parts = [f"{k}={_json_safe(v)!r}" for k, v in kv.items()]
        return " | " + " ".join(parts)

    def debug(self, message: str, **kv: Any) -> None:
        self._logger.debug("%s%s", message, self._format_kv(kv))

    def info(self, message: str, **kv: Any) -> None:
        self._logger.info("%s%s", message, self._format_kv(kv))

    def warning(self, message: str, **kv: Any) -> None:
        self._logger.warning("%s%s", message, self._format_kv(kv))

    def error(self, message: str, **kv: Any) -> None:
        self._logger.error("%s%s", message, self._format_kv(kv))

    def write_jsonl(self, event_type: str, payload: Dict[str, Any]) -> None:
        """Append one structured JSON event record to the session JSONL stream."""
        record = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "session_id": self.session_id,
            "event": event_type,
            **_json_safe(payload),
        }
        with self.jsonl_file_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_ocr_read(
        self,
        *,
        stage: str,
        roi_coords: Optional[Rect],
        raw_detections: Sequence[Tuple[str, float]],
        chosen_text: str,
        parsed_value: Optional[int | str],
        confidence: float,
        elapsed_ms: float,
        pass_name: str = "primary",
    ) -> None:
        det_summary = [f"{txt!r}({prob:.2f})" for txt, prob in raw_detections]
        status = "OK" if parsed_value is not None else "FAIL"
        msg = (
            f"[OCR:{stage}] {status} value={parsed_value!r} text={chosen_text!r} "
            f"conf={confidence:.2f} pass={pass_name} ({elapsed_ms:.1f}ms) "
            f"roi={roi_coords} raw=[{', '.join(det_summary)}]"
        )
        if parsed_value is None:
            self._logger.warning(msg)
        else:
            self._logger.debug(msg)

    def log_card_read(
        self,
        *,
        slot: str,
        card: str,
        rank: Optional[str],
        rank_score: float,
        suit: Optional[str],
        suit_score: float,
        threshold: float,
    ) -> None:
        status = card if card else "--"
        self._logger.debug(
            "[CARD:%-7s] %-3s | rank=%-2s (%.3f) suit=%-2s (%.3f) thresh=%.2f",
            slot,
            status,
            rank or "-",
            rank_score,
            suit or "-",
            suit_score,
            threshold,
        )

    def log_seat_telemetry(
        self,
        *,
        seat_id: int,
        occupied: bool,
        has_cards: bool,
        card_score: float,
        is_dealer: bool,
        name: str = "",
        stack: Optional[int] = None,
        street_bet: Optional[int] = None,
        action: str = "",
    ) -> None:
        d_tag = "(D)" if is_dealer else "   "
        self._logger.debug(
            "[SEAT:%d %s] occupied=%-5s cards=%-5s(%.2f) name=%-12r stack=%-10s bet=%-8s action=%s",
            seat_id,
            d_tag,
            occupied,
            has_cards,
            card_score,
            name,
            stack,
            street_bet,
            action or "-",
        )

    def log_button_scan(
        self,
        *,
        button_name: str,
        template_name: str,
        score: float,
        threshold: float,
        matched_box: Optional[Rect] = None,
        click_point: Optional[Point] = None,
    ) -> None:
        found = score >= threshold and click_point is not None
        tag = "FOUND" if found else "MISS "
        self._logger.debug(
            "[BTN:%-14s] %s score=%.3f (thresh=%.2f) tpl=%s box=%s center=%s",
            button_name,
            tag,
            score,
            threshold,
            template_name,
            matched_box,
            click_point,
        )

    def log_click_action(
        self,
        *,
        button_name: str,
        window_xy: Point,
        screen_xy: Point,
        verified: Optional[bool] = None,
        details: str = "",
    ) -> None:
        ver_str = "n/a" if verified is None else ("VERIFIED" if verified else "UNVERIFIED")
        extra = f" ({details})" if details else ""
        self._logger.info(
            "[CLICK:%-12s] win=%s screen=%s status=%s%s",
            button_name,
            window_xy,
            screen_xy,
            ver_str,
            extra,
        )

    def log_strategy_decision(self, summary: Dict[str, Any]) -> None:
        """Log a readable strategy decision summary and append full details to JSONL."""
        action = str(summary.get("action", "unknown")).upper()
        amount = summary.get("amount", 0)
        preset = summary.get("preset")
        ev = summary.get("ev", 0.0)
        equity = summary.get("equity_win", 0.0)
        street = summary.get("street", "?")
        pos = summary.get("position", "?")
        mode = summary.get("mode", "cash_5max")
        preset_str = f" [{preset}]" if preset else ""
        self._logger.info(
            "[DECISION] %s amount=%s%s | EV=%.1f win_eq=%.1f%% street=%s pos=%s mode=%s",
            action,
            amount,
            preset_str,
            float(ev),
            float(equity) * 100.0,
            street,
            pos,
            mode,
        )
        if "preset_evs" in summary:
            self._logger.debug("[PRESET_EVS] %s", _json_safe(summary["preset_evs"]))
        self.write_jsonl("decision", summary)

    def close(self) -> None:
        """Flush and detach file/stream handlers cleanly."""
        for handler in list(self._handlers):
            try:
                handler.flush()
                handler.close()
            finally:
                self._logger.removeHandler(handler)
        self._handlers.clear()
