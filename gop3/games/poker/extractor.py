"""Headless-safe Poker table state extractor with error artifact capture."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

from gop3.config import CARDS_V2_DIR, PLAYER_DETECTION_DIR, RESOURCES_DIR, Point, PokerLayout
from gop3.core.capture import to_grayscale
from gop3.core.errors import ErrorRecorder
from gop3.core.ocr import parse_chip_amount, pick_best_detection, preprocess_for_easyocr
from gop3.core.vision import extract_roi, match_template_location, match_template_score
from gop3.games.poker.card_classifier import classify_card_v2
from gop3.games.poker.models import PokerTableState


class PokerTableExtractor:
    """
    Extracts pot, call, hero stack, cards, and active opponents from a table frame.
    Extracts action buttons (fold, check, call, raise, etc.)
    """

    def __init__(
        self,
        layout: PokerLayout | None = None,
        cards_dir: Path = CARDS_V2_DIR,
        player_detection_dir: Path = PLAYER_DETECTION_DIR,
        resources_dir: Path = RESOURCES_DIR,
        error_recorder: ErrorRecorder | None = None,
        debug: bool = False,
    ) -> None:
        self.layout = layout or PokerLayout()
        self.cards_dir = Path(cards_dir)
        self.player_detection_dir = Path(player_detection_dir)
        self.resources_dir = Path(resources_dir)
        self.error_recorder = error_recorder or ErrorRecorder()
        self.debug = debug
        self._reader = None
        self._templates: Dict[str, np.ndarray] = {}

    @property
    def reader(self):
        """Lazily initialize EasyOCR on GPU for OCR fallbacks (NVIDIA GPU)."""
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(["en"], gpu=True)
        return self._reader

    def _record_error(
        self,
        *,
        stage: str,
        game_window_image: np.ndarray,
        roi_crop: np.ndarray,
        preprocessed_image: Optional[np.ndarray],
        roi_coords,
        raw_text: str,
        error: str,
    ) -> None:
        if self.error_recorder is None:
            return
        self.error_recorder.record(
            category="poker",
            stage=stage,
            game_window_image=game_window_image,
            roi_crop=roi_crop,
            preprocessed_image=preprocessed_image,
            roi_coords=roi_coords,
            raw_text=raw_text,
            error=error,
        )

    def extract_pot(self, game_window_image: np.ndarray) -> Tuple[Optional[int], str]:
        """Extract the current pot value and raw OCR text (EasyOCR only)."""
        gray = to_grayscale(game_window_image)
        pot_image = extract_roi(gray, self.layout.pot)
        if self.debug:
            cv.imshow("pot_image", pot_image)

        up = cv.resize(pot_image, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
        # allowlist includes M/K/B suffixes so "1M" -> 1,000,000 parses correctly
        results = self.reader.readtext(
            up, allowlist="0123456789,./BMKbmk", text_threshold=0.3
        )
        detections = [item[1] for item in results]
        # take the longest parseable detection so short garbage doesn't win
        text = pick_best_detection(detections, validator=lambda d: parse_chip_amount(d) is not None)
        pot_value = parse_chip_amount(text) if text else None

        if pot_value is None:
            self._record_error(
                stage="pot",
                game_window_image=game_window_image,
                roi_crop=pot_image,
                preprocessed_image=None,
                roi_coords=self.layout.pot,
                raw_text=text,
                error=f"Could not parse pot amount from OCR text: {text!r}",
            )
        return pot_value, text

    def extract_my_money(self, game_window_image: np.ndarray) -> Tuple[Optional[int], str]:
        """Extract the hero's current stack value and raw OCR text (EasyOCR only)."""
        gray = to_grayscale(game_window_image)
        my_money_img = extract_roi(gray, self.layout.my_money)

        if self.debug:
            cv.imshow("my_money", my_money_img)

        # EasyOCR on a wider region that captures the full stack string
        # (the tight my_money ROI can clip leading digits). Threshold first
        # so EasyOCR sees clean high-contrast text and doesn't hallucinate
        # extra digits (e.g. reading "653,684" instead of "53,684").
        # Take the longest parseable detection so short garbage ("39,0")
        # doesn't win.
        wide = gray[720:770, 860:1040]
        up = cv.resize(preprocess_for_easyocr(wide, min_val=200), None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
        detections = [
            item[1]
            for item in self.reader.readtext(
                up, allowlist="0123456789,.", text_threshold=0.3
            )
        ]
        text = pick_best_detection(
            detections, validator=lambda d: parse_chip_amount(d) is not None
        )
        my_money = parse_chip_amount(text) if text else None

        if my_money is None:
            self._record_error(
                stage="my_money",
                game_window_image=game_window_image,
                roi_crop=my_money_img,
                preprocessed_image=None,
                roi_coords=self.layout.my_money,
                raw_text=text,
                error=f"Could not parse my_money amount from OCR text: {text!r}",
            )
        return my_money, text

    def extract_call(self, game_window_image: np.ndarray) -> Tuple[Optional[int], str]:
        """Extract the current call amount (0 for CHECK/CALL ANY, stack for ALL IN) using EasyOCR."""
        gray = to_grayscale(game_window_image)
        call_image = extract_roi(gray, self.layout.call_button)

        up = cv.resize(call_image, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
        results = self.reader.readtext(up, text_threshold=0.3)
        detections = [item[1] for item in results]
        text = " ".join(detections) if detections else ""

        upper = text.upper()
        if "CALL ANY" in upper or "CHECK" in upper:
            return 0, text
        if "ALL IN" in upper:
            my_money, _ = self.extract_my_money(game_window_image)
            return my_money, text

        # pick the longest parseable chip amount so garbage doesn't win
        best = pick_best_detection(
            detections, validator=lambda d: parse_chip_amount(d) is not None
        )
        if best:
            return parse_chip_amount(best), best

        parts = text.split(" ")
        if len(parts) < 2:
            self._record_error(
                stage="call",
                game_window_image=game_window_image,
                roi_crop=call_image,
                preprocessed_image=None,
                roi_coords=self.layout.call_button,
                raw_text=text,
                error=f"Could not parse call amount from OCR text: {text!r}",
            )
            return None, text

        call_value = parse_chip_amount(parts[1])
        if call_value is None:
            self._record_error(
                stage="call",
                game_window_image=game_window_image,
                roi_crop=call_image,
                preprocessed_image=None,
                roi_coords=self.layout.call_button,
                raw_text=text,
                error=f"Could not parse call chip value from token: {parts[1]!r}",
            )
        return call_value, text

    def extract_opponents(self, game_window_image: np.ndarray, threshold: float = 0.60) -> int:
        """Count seated opponents still holding cards."""
        gray = to_grayscale(game_window_image)
        templates = [
            cv.imread(str(path), cv.IMREAD_GRAYSCALE)
            for path in sorted(self.player_detection_dir.iterdir())
            if path.is_file()
        ]
        templates = [t for t in templates if t is not None]

        players_number = 0
        for coords in self.layout.opponents_cards:
            possible_cards = extract_roi(gray, coords)
            for template in templates:
                if match_template_score(possible_cards, template) > threshold:
                    players_number += 1
                    break
        return players_number

    def extract_cards(self, game_window_image: np.ndarray) -> Tuple[List[str], List[str]]:
        """Extract hero hand [left, right] and board [flop1, flop2, flop3, turn, river]."""
        gray = to_grayscale(game_window_image)

        def _classify(coords, pos: str) -> str:
            crop = extract_roi(gray, coords)
            result = classify_card_v2(crop, pos, cards_dir=self.cards_dir)
            if not result:
                return ""
            return "".join(part for part in result if part is not None)

        hand = [
            _classify(self.layout.left_card, "left"),
            _classify(self.layout.right_card, "right"),
        ]
        board = [
            _classify(self.layout.flop1, "flop"),
            _classify(self.layout.flop2, "flop"),
            _classify(self.layout.flop3, "flop"),
            _classify(self.layout.turn, "flop"),
            _classify(self.layout.river, "flop"),
        ]
        return hand, board

    def extract_table_values(self, game_window_image: np.ndarray) -> PokerTableState:
        """Extract only money, pot, and call values (fast path for table-value checks)."""
        my_money, money_raw = self.extract_my_money(game_window_image)
        pot, pot_raw = self.extract_pot(game_window_image)
        call_amount, call_raw = self.extract_call(game_window_image)
        return PokerTableState(
            my_money=my_money,
            pot=pot,
            call_amount=call_amount,
            raw_ocr={"my_money": money_raw, "pot": pot_raw, "call": call_raw},
        )

    def extract_state(self, game_window_image: np.ndarray) -> PokerTableState:
        """Extract full Poker table state (opponents, cards, money, pot, call)."""
        opponents = self.extract_opponents(game_window_image)
        hand, board = self.extract_cards(game_window_image)
        values = self.extract_table_values(game_window_image)
        values.hand = hand
        values.board = board
        values.opponents = opponents
        return values

    def _template(self, filename: str) -> Optional[np.ndarray]:
        if filename not in self._templates:
            path = self.resources_dir / filename
            img = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
            if img is None:
                if self.debug:
                    print(f"[WARN] Poker template not found: {path}")
                self._templates[filename] = None
            else:
                self._templates[filename] = img
        return self._templates[filename]

    def _find_button(
        self,
        game_window_image: np.ndarray,
        template_filename: str,
        threshold: float = 0.7,
        offset: int = 15,
    ) -> Optional[Point]:
        """Template-match a button on screen. Returns center point or None."""
        gray = to_grayscale(game_window_image)
        template = self._template(template_filename)
        if template is None:
            return None
        if match_template_score(gray, template) > threshold:
            top_left = match_template_location(gray, template)
            return (top_left[0] + offset, top_left[1] + offset)
        return None

    def find_fold_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        return self._find_button(game_window_image, "poker_fold_button.png", threshold)

    def find_check_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        return self._find_button(game_window_image, "poker_check_button.png", threshold)

    def find_call_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        return self._find_button(game_window_image, "poker_call_button.png", threshold)

    def find_all_in_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        return self._find_button(game_window_image, "poker_all_in_button.png", threshold)

    def find_call_all_in_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        return self._find_button(game_window_image, "poker_call_all_in_button.png", threshold)

    def find_bet_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        return self._find_button(game_window_image, "poker_bet_button.png", threshold)

    def find_confirm_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        return self._find_button(game_window_image, "poker_confirm_button.png", threshold)

    def find_raise_12_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        """Raise 1/2 pot button."""
        return self._find_button(game_window_image, "poker_raise_12.png", threshold)

    def find_raise_34_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        """Raise 3/4 pot button."""
        return self._find_button(game_window_image, "poker_raise_34.png", threshold)

    def _find_button_multi(
        self,
        game_window_image: np.ndarray,
        template_filenames: list[str],
        threshold: float = 0.7,
        offset: int = 15,
    ) -> Optional[Point]:
        """Template-match multiple templates, return the best scoring result.

        Returns the point of the highest-scoring template match above threshold,
        or None if none match.
        """
        gray = to_grayscale(game_window_image)
        best_point: Optional[Point] = None
        best_score = threshold

        for filename in template_filenames:
            template = self._template(filename)
            if template is None:
                continue
            score = match_template_score(gray, template)
            if score > best_score:
                top_left = match_template_location(gray, template)
                best_point = (top_left[0] + offset, top_left[1] + offset)
                best_score = score

        return best_point

    def find_raise_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        """Generic raise button (opens custom raise input).

        Tries both raise button template versions and picks the one with
        the best match score, since GOP3 may render the button differently
        depending on game state.
        """
        return self._find_button_multi(
            game_window_image,
            ["poker_raise_button.png", "poker_raise_button_v2.png"],
            threshold,
        )

    def find_raise_all_in_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        """Raise all-in button."""
        return self._find_button(game_window_image, "poker_raise_all_in_button.png", threshold)

    def find_raise_pot_button(
            self, game_window_image: np.ndarray,
            threshold: float = 0.7
        ) -> Optional[Point]:
        """Raise pot-sized button."""
        return self._find_button(game_window_image, "poker_raise_pot_button.png", threshold)
