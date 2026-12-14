"""Lazy EasyOCR + template-matching extractor for Blackjack."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2 as cv
import numpy as np

from gop3.config import BlackjackLayout, Point, Rect, RESOURCES_DIR
from gop3.core.capture import to_grayscale
from gop3.core.errors import ErrorRecorder
from gop3.core.vision import extract_roi, match_template_location, match_template_score


def fix_extracted_cards_value(cards_value: str) -> str:
    """Apply known EasyOCR misread normalizations for Blackjack card totals."""
    if "(6" in cards_value:
        cards_value = "10"
    if cards_value in ("I/1", "MI)"):
        cards_value = "1/11"
    if cards_value == "74":
        cards_value = "4"
    if cards_value == "66":
        cards_value = "6"
    if cards_value == "I1":
        cards_value = "11"
    if cards_value == "I":
        cards_value = "10"
    if cards_value == "(8":
        cards_value = "8"
    return cards_value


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

    def read_value_crop(self, roi_crop: np.ndarray) -> Tuple[str, np.ndarray]:
        """Preprocess a card-value crop and read text via EasyOCR."""
        upscaled = cv.resize(roi_crop, None, fx=3, fy=3, interpolation=cv.INTER_LINEAR)
        blur = cv.blur(upscaled, (5, 5))
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (7, 7))
        processed_img = cv.morphologyEx(blur, cv.MORPH_CLOSE, kernel)
        results = [item[1] for item in self.reader.readtext(processed_img, text_threshold=0.3)]
        raw_text = results[0] if results else ""
        return raw_text, processed_img

    def extract_total(
        self,
        game_window_image: np.ndarray,
        roi_coords: Rect,
        stage: str,
        min_value: Optional[int] = None,
        max_value: Optional[int] = None,
    ) -> Tuple[int, bool]:
        """Extract (numeric_total, is_soft) from a card-value ROI, recording errors on failure."""
        if min_value is None:
            min_value = 2
        if max_value is None:
            max_value = 11 if stage == "dealer_card" else 21

        gray = to_grayscale(game_window_image)
        roi_crop = extract_roi(gray, roi_coords)
        raw_text, processed_img = self.read_value_crop(roi_crop)
        fixed = fix_extracted_cards_value(raw_text)

        if not is_valid_card_value_text(fixed):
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

        is_soft = fixed.count("/") == 1
        numeric_str = fixed[-2:] if is_soft else fixed
        numeric_val = int(numeric_str)

        if not (min_value <= numeric_val <= max_value):
            self.error_recorder.record(
                category="blackjack",
                stage=stage,
                game_window_image=game_window_image,
                roi_crop=roi_crop,
                preprocessed_image=processed_img,
                roi_coords=roi_coords,
                raw_text=raw_text,
                error=(
                    f"Blackjack {stage} value {numeric_val} out of valid range "
                    f"[{min_value}, {max_value}] (raw={raw_text!r})"
                ),
                extra={"parsed_value": numeric_val, "min_value": min_value, "max_value": max_value},
            )
            raise ValueError(
                f"Blackjack {stage} value {numeric_val} out of valid range [{min_value}, {max_value}]"
            )

        return numeric_val, is_soft

    def has_hit_button(self, game_window_image: np.ndarray, threshold: float = 0.9) -> bool:
        gray = to_grayscale(game_window_image)
        return match_template_score(gray, self._template("bj_hit_button.png")) > threshold

    def has_split_button(self, game_window_image: np.ndarray, threshold: float = 0.9) -> bool:
        gray = to_grayscale(game_window_image)
        return match_template_score(gray, self._template("bj_split_button.png")) > threshold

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
