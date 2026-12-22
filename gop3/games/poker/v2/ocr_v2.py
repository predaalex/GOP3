"""Precision GPU EasyOCR reader with confidence tracking, multi-pass fallbacks, and failure bundles."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from gop3.config import PokerLayout, Rect
from gop3.core.capture import to_grayscale
from gop3.core.ocr import parse_chip_amount
from gop3.core.vision import extract_roi
from gop3.games.poker.v2.logging_utils import (
    COLOR_FAIL,
    COLOR_OK,
    FailureCapture,
    PokerV2Logger,
    ROIAnnotation,
)

MY_MONEY_WIDE_ROI: Rect = ((860, 720), (1040, 770))


@dataclass
class OCRReadResult:
    """Structured result of an OCR extraction stage including confidence and raw tokens."""

    stage: str
    value: Optional[int | str]
    chosen_text: str
    confidence: float
    detections: List[Tuple[str, float]] = field(default_factory=list)
    roi_coords: Optional[Rect] = None
    pass_name: str = "primary"
    elapsed_ms: float = 0.0
    preprocessed_image: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.value is not None


_LEFT_GROUP_RE = re.compile(r"^\d{1,4}(?:[,.]\d{3})*$")
_RIGHT_GROUP_RE = re.compile(r"^\d{3}(?:[,.]\d{3})*$")
_STRICT_THOUSANDS_RE = re.compile(r"^(?:0|[1-9]\d{0,2}(?:[,.]\d{3})*)$")
_STRICT_SUFFIX_RE = re.compile(r"^(?:0|[1-9]\d{0,2})(?:\.\d+)?[kmbKMB]$")
_HAS_SUFFIX_RE = re.compile(r"[kmbKMB]$")


def _merge_adjacent_chip_tokens(
    raw_results: Sequence[Tuple[Any, str, float]],
) -> List[Tuple[str, float]]:
    """Recombine same-line thousands-group tokens split across commas by EasyOCR (e.g. '39' + '600' -> '39,600')."""
    boxes: List[Tuple[float, float, float, float, str, float]] = []
    for item in raw_results:
        bbox, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        y_mid = 0.5 * (y1 + y2)
        height = max(1.0, y2 - y1)
        boxes.append((x1, x2, y_mid, height, text, conf))

    boxes.sort(key=lambda b: b[0])
    if any(b[5] >= 0.30 for b in boxes):
        boxes = [b for b in boxes if b[5] >= 0.25]
    if boxes:
        max_h = max(b[3] for b in boxes)
        if any(b[5] >= 0.60 and b[3] >= 0.60 * max_h for b in boxes):
            boxes = [b for b in boxes if not (b[3] < 0.45 * max_h and b[5] < 0.45)]
    merged: List[Tuple[str, float]] = []
    if not boxes:
        return merged

    cur_x1, cur_x2, cur_ymid, cur_h, cur_text, cur_conf = boxes[0]
    for nxt_x1, nxt_x2, nxt_ymid, nxt_h, nxt_text, nxt_conf in boxes[1:]:
        ref_h = max(cur_h, nxt_h)
        same_line = abs(nxt_ymid - cur_ymid) <= 0.5 * ref_h
        gap = nxt_x1 - cur_x2
        adjacent = (-0.5 * ref_h) <= gap <= (1.35 * ref_h)
        confident = cur_conf >= 0.45 and nxt_conf >= 0.45
        prev_clean = cur_text.strip().rstrip(",.")
        nxt_clean = nxt_text.strip().lstrip(",.")
        is_thousands_pair = bool(
            _LEFT_GROUP_RE.match(prev_clean) and _RIGHT_GROUP_RE.match(nxt_clean)
        )

        if same_line and adjacent and confident and is_thousands_pair:
            cur_text = f"{prev_clean},{nxt_clean}"
            cur_x2 = max(cur_x2, nxt_x2)
            cur_ymid = 0.5 * (cur_ymid + nxt_ymid)
            cur_h = max(cur_h, nxt_h)
            cur_conf = min(cur_conf, nxt_conf)
        else:
            merged.append((cur_text, cur_conf))
            cur_x1, cur_x2, cur_ymid, cur_h, cur_text, cur_conf = (
                nxt_x1,
                nxt_x2,
                nxt_ymid,
                nxt_h,
                nxt_text,
                nxt_conf,
            )

    merged.append((cur_text, cur_conf))
    return merged


def _pick_best_scored_detection(
    detections: Sequence[Tuple[str, float]],
    validator: Optional[Callable[[str], bool]] = None,
) -> Tuple[str, float]:
    """Pick the longest valid detection (breaking ties by confidence)."""
    if not detections:
        return "", 0.0
    pool = [item for item in detections if validator(item[0])] if validator else list(detections)
    if not pool:
        return "", 0.0
    if any(prob >= 0.45 for _, prob in pool):
        pool = [item for item in pool if item[1] >= 0.35]
    best_text, best_prob = max(pool, key=lambda item: (len(item[0]), item[1]))
    return best_text, float(best_prob)


def _score_chip_candidate(
    chosen: str,
    conf: float,
    detections: Sequence[Tuple[str, float]],
) -> Tuple[float, bool]:
    """Score a parsed chip OCR candidate across passes and report whether it is clean enough to short-circuit."""
    tok = chosen.strip().rstrip(",.")
    has_suffix = bool(_HAS_SUFFIX_RE.search(tok))
    digits = re.sub(r"\D", "", tok)
    malformed_sep = False
    if not has_suffix and ("," in tok or "." in tok):
        parts = re.split(r"[,.]+", tok)
        if any(len(p) != 3 for p in parts[1:]):
            malformed_sep = True
    leading_zero = (not has_suffix) and len(digits) > 1 and digits[0] == "0"
    malformed_suffix = False
    if has_suffix:
        body = tok[:-1].replace(",", "")
        int_part = body.split(".", 1)[0]
        int_digits = re.sub(r"\D", "", int_part)
        if not int_digits or len(int_digits) >= 4 or (len(int_digits) > 1 and int_digits[0] == "0"):
            malformed_suffix = True
    valid_sibs = [t for t, p in detections if p >= 0.50 and parse_chip_amount(t) is not None]
    unmerged_sib = len(valid_sibs) > 1
    strict_fmt = bool(_STRICT_SUFFIX_RE.match(tok)) if has_suffix else bool(_STRICT_THOUSANDS_RE.match(tok))
    score = conf
    if strict_fmt:
        score += 0.35
    if malformed_sep:
        score -= 0.50
    if malformed_suffix:
        score -= 0.75
    if leading_zero:
        score -= 0.45
    if unmerged_sib:
        score -= 0.35
    is_clean = (
        (conf >= 0.85)
        and (not malformed_sep)
        and (not malformed_suffix)
        and (not leading_zero)
        and (not unmerged_sib)
    )
    return float(score), is_clean


def _select_best_chip_candidate(
    candidates: Sequence[Tuple[float, int, str, float, List[Tuple[str, float]], str, np.ndarray]],
) -> Tuple[float, int, str, float, List[Tuple[str, float]], str, np.ndarray]:
    """Select the best chip OCR candidate across passes, rewarding non-malformed cross-pass consensus."""
    valid_value_counts: dict[int, int] = {}
    for cand in candidates:
        if cand[0] >= 0.50:
            val = cand[1]
            valid_value_counts[val] = valid_value_counts.get(val, 0) + 1

    def _rank_key(
        cand: Tuple[float, int, str, float, List[Tuple[str, float]], str, np.ndarray],
    ) -> Tuple[float, float, int]:
        score, val, _chosen, conf = cand[0], cand[1], cand[2], cand[3]
        agree = valid_value_counts.get(val, 1) if score >= 0.50 else 1
        consensus_bonus = 0.50 * (agree - 1)
        return (score + consensus_bonus, conf, agree)

    return max(candidates, key=_rank_key)


class PokerOCRV2:
    """High-precision EasyOCR wrapper with structured debug logging and FailureCapture integration."""

    def __init__(
        self,
        reader=None,
        layout: Optional[PokerLayout] = None,
        logger: Optional[PokerV2Logger] = None,
        failure_capture: Optional[FailureCapture] = None,
        text_threshold: float = 0.3,
    ) -> None:
        self._reader = reader
        self.layout = layout or PokerLayout()
        self.logger = logger
        self.failure_capture = failure_capture
        self.text_threshold = text_threshold

    @property
    def reader(self):
        """Lazily initialize EasyOCR on NVIDIA GPU unless an existing reader was injected."""
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(["en"], gpu=True)
        return self._reader

    def _run_easyocr_raw(
        self,
        image: np.ndarray,
        allowlist: Optional[str] = None,
    ) -> List[Tuple[Any, str, float]]:
        kwargs = {"text_threshold": self.text_threshold}
        if allowlist:
            kwargs["allowlist"] = allowlist
        return list(self.reader.readtext(image, **kwargs))

    def _run_easyocr(
        self,
        image: np.ndarray,
        allowlist: Optional[str] = None,
        *,
        merge_chip_groups: bool = False,
    ) -> List[Tuple[str, float]]:
        raw = self._run_easyocr_raw(image, allowlist=allowlist)
        if merge_chip_groups:
            return _merge_adjacent_chip_tokens(raw)
        return [(str(item[1]).strip(), float(item[2])) for item in raw if str(item[1]).strip()]

    def read_chip_roi(
        self,
        game_window_image: np.ndarray,
        roi_coords: Rect,
        *,
        stage: str,
        threshold_first: bool = False,
        thresh_min_val: int = 200,
        allow_suffixes_primary: bool = True,
        record_on_failure: bool = True,
    ) -> OCRReadResult:
        """Read a chip integer from `roi_coords` using a primary pass + fallback preprocessing pass."""
        t0 = time.perf_counter()
        gray = to_grayscale(game_window_image)
        crop = extract_roi(gray, roi_coords)
        if crop.size == 0:
            res = OCRReadResult(stage=stage, value=None, chosen_text="", confidence=0.0, roi_coords=roi_coords)
            return res

        up = cv.resize(crop, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
        p50 = float(np.percentile(up, 50))
        p95 = float(np.percentile(up, 95))
        thr95 = max(55, int(p50 + 0.55 * (p95 - p50)))
        _, bw95 = cv.threshold(up, thr95, 255, cv.THRESH_BINARY_INV)
        _, otsu = cv.threshold(up, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

        primary_allow = "0123456789,./BMKbmk" if allow_suffixes_primary else "0123456789,."
        passes: List[Tuple[str, np.ndarray, str]] = []
        if threshold_first:
            passes.append((f"bw95_{thr95}_3x", bw95, primary_allow))
            passes.append(("raw_3x_fallback", up, "0123456789,./BMKbmk"))
            passes.append(("otsu_3x_fallback", otsu, primary_allow))
        else:
            passes.append(("raw_3x", up, primary_allow))
            passes.append((f"bw95_{thr95}_3x", bw95, primary_allow))
            passes.append(("otsu_3x", otsu, primary_allow))

        last_detections: List[Tuple[str, float]] = []
        last_preproc: Optional[np.ndarray] = None
        last_pass = passes[0][0]
        candidates: List[Tuple[float, int, str, float, List[Tuple[str, float]], str, np.ndarray]] = []

        for idx, (pass_name, pre_img, allowlist) in enumerate(passes):
            detections = self._run_easyocr(pre_img, allowlist=allowlist, merge_chip_groups=True)
            chosen, conf = _pick_best_scored_detection(
                detections,
                validator=lambda tok: parse_chip_amount(tok) is not None,
            )
            parsed = parse_chip_amount(chosen) if chosen else None
            last_detections = detections
            last_preproc = pre_img
            last_pass = pass_name

            if parsed is not None:
                score, is_clean = _score_chip_candidate(chosen, conf, detections)
                candidates.append((score, parsed, chosen, conf, detections, pass_name, pre_img))
                if idx == 0 and is_clean:
                    break

        if candidates:
            _, parsed, chosen, conf, detections, pass_name, pre_img = _select_best_chip_candidate(candidates)
            elapsed = (time.perf_counter() - t0) * 1000.0
            result = OCRReadResult(
                stage=stage,
                value=parsed,
                chosen_text=chosen,
                confidence=conf,
                detections=detections,
                roi_coords=roi_coords,
                pass_name=pass_name,
                elapsed_ms=elapsed,
                preprocessed_image=pre_img,
            )
            if self.logger is not None:
                self.logger.log_ocr_read(
                    stage=stage,
                    roi_coords=roi_coords,
                    raw_detections=detections,
                    chosen_text=chosen,
                    parsed_value=parsed,
                    confidence=conf,
                    elapsed_ms=elapsed,
                    pass_name=pass_name,
                )
            return result

        elapsed = (time.perf_counter() - t0) * 1000.0
        raw_joined = " ".join(t for t, _ in last_detections)
        if self.logger is not None:
            self.logger.log_ocr_read(
                stage=stage,
                roi_coords=roi_coords,
                raw_detections=last_detections,
                chosen_text=raw_joined,
                parsed_value=None,
                confidence=0.0,
                elapsed_ms=elapsed,
                pass_name=last_pass,
            )
        if record_on_failure and self.failure_capture is not None:
            self.failure_capture.capture(
                stage=f"ocr_{stage}",
                error=f"Could not parse chip amount for stage={stage!r} from detections={last_detections!r}",
                game_window_image=game_window_image,
                roi_crop=crop,
                preprocessed_image=last_preproc,
                roi_coords=roi_coords,
                raw_text=raw_joined,
                annotations=[
                    ROIAnnotation(label=stage, coords=roi_coords, text=raw_joined or "EMPTY", color=COLOR_FAIL)
                ],
                extra={"detections": last_detections, "pass_name": last_pass, "elapsed_ms": round(elapsed, 2)},
            )
        return OCRReadResult(
            stage=stage,
            value=None,
            chosen_text=raw_joined,
            confidence=0.0,
            detections=last_detections,
            roi_coords=roi_coords,
            pass_name=last_pass,
            elapsed_ms=elapsed,
            preprocessed_image=last_preproc,
        )

    def read_text_roi(
        self,
        game_window_image: np.ndarray,
        roi_coords: Rect,
        *,
        stage: str,
        allowlist: Optional[str] = None,
        upscale: float = 3.0,
    ) -> OCRReadResult:
        """Read free-form text (action badges, hand-rank label, player names) from `roi_coords`."""
        t0 = time.perf_counter()
        gray = to_grayscale(game_window_image)
        crop = extract_roi(gray, roi_coords)
        if crop.size == 0:
            return OCRReadResult(stage=stage, value=None, chosen_text="", confidence=0.0, roi_coords=roi_coords)

        up = (
            cv.resize(crop, None, fx=upscale, fy=upscale, interpolation=cv.INTER_CUBIC)
            if upscale != 1.0
            else crop
        )
        detections = self._run_easyocr(up, allowlist=allowlist)
        joined = " ".join(tok for tok, _ in detections).strip()
        avg_conf = float(sum(p for _, p in detections) / len(detections)) if detections else 0.0
        elapsed = (time.perf_counter() - t0) * 1000.0

        if self.logger is not None:
            self.logger.log_ocr_read(
                stage=stage,
                roi_coords=roi_coords,
                raw_detections=detections,
                chosen_text=joined,
                parsed_value=joined if joined else None,
                confidence=avg_conf,
                elapsed_ms=elapsed,
                pass_name=f"text_{upscale:.0f}x",
            )
        return OCRReadResult(
            stage=stage,
            value=joined if joined else None,
            chosen_text=joined,
            confidence=avg_conf,
            detections=detections,
            roi_coords=roi_coords,
            pass_name=f"text_{upscale:.0f}x",
            elapsed_ms=elapsed,
            preprocessed_image=up,
        )

    def extract_pot(self, game_window_image: np.ndarray, record_on_failure: bool = True) -> OCRReadResult:
        return self.read_chip_roi(
            game_window_image,
            self.layout.pot,
            stage="pot",
            threshold_first=False,
            thresh_min_val=190,
            allow_suffixes_primary=True,
            record_on_failure=record_on_failure,
        )

    def extract_my_money(self, game_window_image: np.ndarray, record_on_failure: bool = True) -> OCRReadResult:
        return self.read_chip_roi(
            game_window_image,
            MY_MONEY_WIDE_ROI,
            stage="my_money",
            threshold_first=False,
            thresh_min_val=200,
            allow_suffixes_primary=False,
            record_on_failure=record_on_failure,
        )

    def extract_bank_balance(
        self,
        game_window_image: np.ndarray,
        record_on_failure: bool = False,
    ) -> OCRReadResult:
        """Extract the top-left total bankroll chip balance."""
        return self.read_chip_roi(
            game_window_image,
            self.layout.bank_balance,
            stage="bank_balance",
            threshold_first=False,
            thresh_min_val=200,
            allow_suffixes_primary=False,
            record_on_failure=record_on_failure,
        )

    def extract_call(
        self,
        game_window_image: np.ndarray,
        *,
        known_my_money: Optional[int] = None,
        record_on_failure: bool = True,
    ) -> OCRReadResult:
        """Extract call amount (0 for CHECK / CALL ANY, hero stack for ALL IN, else chip amount)."""
        t0 = time.perf_counter()
        gray = to_grayscale(game_window_image)
        crop = extract_roi(gray, self.layout.call_button)
        up = cv.resize(crop, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
        detections = self._run_easyocr(up)
        full_text = " ".join(tok for tok, _ in detections).strip()
        upper = full_text.upper()
        avg_conf = float(sum(p for _, p in detections) / len(detections)) if detections else 0.0

        parsed_val: Optional[int] = None
        chosen = full_text

        if "CALL ANY" in upper or "CHECK" in upper:
            parsed_val = 0
        elif "ALL IN" in upper:
            if known_my_money is not None:
                parsed_val = known_my_money
            else:
                mm = self.extract_my_money(game_window_image, record_on_failure=record_on_failure)
                parsed_val = int(mm.value) if isinstance(mm.value, int) else None
        else:
            best_tok, best_prob = _pick_best_scored_detection(
                detections,
                validator=lambda tok: parse_chip_amount(tok) is not None,
            )
            if best_tok:
                parsed_val = parse_chip_amount(best_tok)
                chosen = best_tok
                avg_conf = best_prob
            else:
                parts = full_text.split()
                if len(parts) >= 2:
                    parsed_val = parse_chip_amount(parts[1])
                    chosen = parts[1]

        elapsed = (time.perf_counter() - t0) * 1000.0
        if self.logger is not None:
            self.logger.log_ocr_read(
                stage="call",
                roi_coords=self.layout.call_button,
                raw_detections=detections,
                chosen_text=chosen,
                parsed_value=parsed_val,
                confidence=avg_conf,
                elapsed_ms=elapsed,
                pass_name="call_3x",
            )

        if parsed_val is None and record_on_failure and self.failure_capture is not None:
            self.failure_capture.capture(
                stage="ocr_call",
                error=f"Could not parse call amount from detections={detections!r}",
                game_window_image=game_window_image,
                roi_crop=crop,
                preprocessed_image=up,
                roi_coords=self.layout.call_button,
                raw_text=full_text,
                annotations=[
                    ROIAnnotation(
                        label="call_button",
                        coords=self.layout.call_button,
                        text=full_text or "EMPTY",
                        color=COLOR_FAIL,
                    )
                ],
                extra={"detections": detections, "elapsed_ms": round(elapsed, 2)},
            )

        return OCRReadResult(
            stage="call",
            value=parsed_val,
            chosen_text=chosen,
            confidence=avg_conf,
            detections=detections,
            roi_coords=self.layout.call_button,
            pass_name="call_3x",
            elapsed_ms=elapsed,
            preprocessed_image=up,
        )

    def build_core_annotations(
        self,
        my_money_res: OCRReadResult,
        pot_res: OCRReadResult,
        call_res: OCRReadResult,
    ) -> List[ROIAnnotation]:
        """Build visual ROI annotations for core chip readings."""
        out: List[ROIAnnotation] = []
        for res in (my_money_res, pot_res, call_res):
            if res.roi_coords is not None:
                out.append(
                    ROIAnnotation(
                        label=res.stage,
                        coords=res.roi_coords,
                        text=f"{res.value} ({res.confidence:.2f})",
                        color=COLOR_OK if res.ok else COLOR_FAIL,
                    )
                )
        return out
