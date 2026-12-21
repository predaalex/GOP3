"""Lazy EasyOCR + template-matching extractor for Blackjack."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2 as cv
import numpy as np

from gop3.config import BlackjackLayout, Point, Rect, RESOURCES_DIR
from gop3.core.capture import to_grayscale
from gop3.core.errors import ErrorRecorder
from gop3.core.ocr import pick_best_detection
from gop3.core.vision import extract_roi, match_template_location, match_template_score


def fix_extracted_cards_value(cards_value: str) -> str:
    """Normalize extracted card-value text (whitespace cleanup only; OCR tuned directly)."""
    return cards_value.strip()


def is_valid_card_value_text(value: str) -> bool:
    """Return True if normalized OCR text is an int or 'a/b' soft-total string."""
    if value.isdigit():
        return True
    return value.count("/") == 1 and value.replace("/", "").isdigit()


class BlackjackExtractor:
    """Reads Blackjack totals and button states from game window screenshots."""

    def __init__(
        self,
        layout: BlackjackLayout | None = None,
        resources_dir: Path = RESOURCES_DIR,
        error_recorder: ErrorRecorder | None = None,
        gpu: bool = True,
    ) -> None:
        self.layout = layout or BlackjackLayout()
        self.resources_dir = Path(resources_dir)
        self.error_recorder = error_recorder or ErrorRecorder()
        self.gpu = gpu
        self._reader = None
        self._templates: Dict[str, np.ndarray] = {}

    @property
    def reader(self):
        """Lazily initialize EasyOCR so importing this module stays fast and test-safe."""
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(["en"], gpu=self.gpu)
        return self._reader

    def _template(self, filename: str) -> np.ndarray:
        if filename not in self._templates:
            path = self.resources_dir / filename
            img = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Blackjack template not found: {path}")
            self._templates[filename] = img
        return self._templates[filename]

    def read_value_crop(
        self, roi_crop: np.ndarray, fx: int = 3
    ) -> Tuple[str, np.ndarray]:
        """Upscale a card-value crop and read digits/'/' via EasyOCR.

        Picks the longest detection that is a valid card-total string so OCR
        fragments or garbage never shadow a good read.
        """
        processed_img = cv.resize(
            roi_crop, None, fx=fx, fy=fx, interpolation=cv.INTER_CUBIC
        )
        results = [
            item[1]
            for item in self.reader.readtext(
                processed_img,
                allowlist="0123456789/",
                text_threshold=0.3,
            )
        ]

        def _valid_card_det(det: str) -> bool:
            return is_valid_card_value_text(fix_extracted_cards_value(det))

        raw_text = pick_best_detection(results, validator=_valid_card_det)
        return raw_text, processed_img

    def _parse_valid_total(self, fixed: str) -> Optional[Tuple[int, bool]]:
        """Return (numeric_val, is_soft) if `fixed` is a valid card-total string."""
        if not is_valid_card_value_text(fixed):
            return None
        is_soft = fixed.count("/") == 1
        numeric_str = fixed.split("/", 1)[1] if is_soft else fixed
        return int(numeric_str), is_soft

    def _card_sum_fallback(self, game_window_image: np.ndarray) -> Optional[Tuple[int, int]]:
        """Sum readable card ranks in the player-cards area when value OCR is a fragment.

        Used as a last resort for busted hands whose total is not printed anywhere
        on screen (e.g. a 9-K-7 bust reads as fragments). Only consulted when the
        value-ROI OCR yields nothing usable.

        Returns (total, rank_char_count). A detection only contributes when every
        character is a recognizable rank, which keeps UI garbage (e.g. "Juuuu") from
        corrupting the sum.
        """
        gray = to_grayscale(game_window_image)
        crop = gray[520:620, 700:950]
        up = cv.resize(crop, None, fx=6, fy=6, interpolation=cv.INTER_CUBIC)
        results = self.reader.readtext(up, text_threshold=0.2)

        rank_values = {
            "A": 11,
            "2": 2,
            "3": 3,
            "4": 4,
            "5": 5,
            "6": 6,
            "7": 7,
            "8": 8,
            "9": 9,
            "T": 10,
            "J": 10,
            "Q": 10,
            "K": 10,
        }
        total = 0
        count = 0
        for _, text, _ in results:
            upper = text.upper()
            if not upper or any(ch not in rank_values for ch in upper):
                continue  # skip non-pure detections (UI garbage, symbols, etc.)
            for ch in upper:
                total += rank_values[ch]
                count += 1
        if count == 0:
            return None
        return total, count

    def extract_total(
        self,
        game_window_image: np.ndarray,
        roi_coords: Rect,
        stage: str,
        min_value: Optional[int] = None,
        max_value: Optional[int] = None,
    ) -> Tuple[int, bool]:
        """Extract (numeric_total, is_soft) from a card-value ROI, recording errors on failure.

        Tries the value ROI at 3x magnification first, then 6x if that fails. For
        the player hand, a card-rank sum fallback is used as a last resort when the
        printed total is missing (e.g. a busted hand whose total never appears on
        screen).
        """
        if min_value is None:
            min_value = 2
        if max_value is None:
            max_value = 11 if stage == "dealer_card" else 31

        gray = to_grayscale(game_window_image)
        roi_crop = extract_roi(gray, roi_coords)

        def _try(val_text: str) -> Optional[Tuple[int, bool, str, str, np.ndarray]]:
            fixed_v = fix_extracted_cards_value(val_text)
            parsed = self._parse_valid_total(fixed_v)
            if parsed is None:
                return None
            numeric_val, is_soft = parsed
            if not (min_value <= numeric_val <= max_value):
                return None
            return numeric_val, is_soft, fixed_v, val_text, processed_img

        raw_text, processed_img = self.read_value_crop(roi_crop, fx=3)
        result = _try(raw_text)
        if result is None:
            raw_text_hi, processed_hi = self.read_value_crop(roi_crop, fx=6)
            result = _try(raw_text_hi)
            if result is not None:
                raw_text, processed_img = raw_text_hi, processed_hi

        if result is None and stage == "player_card":
            card_sum = self._card_sum_fallback(game_window_image)
            if card_sum is not None:
                total, count = card_sum
                if count >= 2 and min_value <= total <= max_value:
                    return total, False

        # Conservative override: a lone single-digit, non-soft player read is
        # usually an OCR fragment when the real total is a multi-card bust that
        # is never printed (e.g. a 9-K-7 hand reads as "2"). Trust the card-rank
        # sum only when it is a clean, multi-card total >= 12 that differs.
        if (
            result is not None
            and stage == "player_card"
            and not result[1]
            and len(str(result[0])) == 1
        ):
            card_sum = self._card_sum_fallback(game_window_image)
            if card_sum is not None:
                total, count = card_sum
                if (
                    count >= 2
                    and 12 <= total <= max_value
                    and total != result[0]
                ):
                    return total, False

        if result is None:
            fixed = fix_extracted_cards_value(raw_text)
            self.error_recorder.record(
                category="blackjack",
                stage=stage,
                game_window_image=game_window_image,
                roi_crop=roi_crop,
                preprocessed_image=processed_img,
                roi_coords=roi_coords,
                raw_text=raw_text,
                error=f"Invalid Blackjack card total {fixed!r} (raw={raw_text!r})",
            )
            raise ValueError(f"Could not parse Blackjack {stage} value: {fixed!r}")

        numeric_val, is_soft, fixed, raw_text, _ = result
        return numeric_val, is_soft

    def has_hit_button(self, game_window_image: np.ndarray, threshold: float = 0.9) -> bool:
        gray = to_grayscale(game_window_image)
        return match_template_score(gray, self._template("bj_hit_button.png")) > threshold

    def has_stand_button(self, game_window_image: np.ndarray, threshold: float = 0.9) -> bool:
        gray = to_grayscale(game_window_image)
        return match_template_score(gray, self._template("bj_stand_button.png")) > threshold

    def has_split_button(self, game_window_image: np.ndarray, threshold: float = 0.9) -> bool:
        gray = to_grayscale(game_window_image)
        templates = ["bj_split_button1.png", "bj_split_button2.png"]
        return max(
            match_template_score(gray, self._template(template))
            for template in templates
        ) > threshold

    def has_double_button(self, game_window_image: np.ndarray, threshold: float = 0.9) -> bool:
        gray = to_grayscale(game_window_image)
        return match_template_score(gray, self._template("bj_double_button.png")) > threshold

    def has_bet_prompt(self, game_window_image: np.ndarray, threshold: float = 0.9) -> bool:
        gray = to_grayscale(game_window_image)
        return match_template_score(gray, self._template("bj_set_your_bets_text.png")) > threshold

    def find_ad_close_button(
        self, game_window_image: np.ndarray, threshold: float = 0.7
    ) -> Optional[Point]:
        gray = to_grayscale(game_window_image)
        template = self._template("X_ADs.png")
        if match_template_score(gray, template) > threshold:
            top_left = match_template_location(gray, template)
            return (top_left[0] + 10, top_left[1] + 10)
        return None
