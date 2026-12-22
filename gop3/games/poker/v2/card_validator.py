"""Precision v2 card classifier, 2D mini-card cross-validator, and GOP3 hand-rank badge sanity gate."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from gop3.config import CARDS_V2_DIR, PokerLayout, Rect
from gop3.core.vision import extract_roi, match_template_score
from gop3.games.poker.v2.logging_utils import (
    COLOR_FAIL,
    COLOR_OK,
    COLOR_WARN,
    FailureCapture,
    PokerV2Logger,
    ROIAnnotation,
)
from gop3.games.poker.v2.modes import GameMode, ModeProfile, get_mode_profile
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2

HAND_RANK_BADGE_ROI: Rect = ((880, 752), (1085, 802))
MINI_WIDGET_ROI: Rect = ((1494, 850), (1586, 934))

# In cards_v2/left/rank and cards_v2/right/rank, c.png is a Spade image and s.png is a Club image.
HOLE_CARD_SUIT_REMAP: Dict[str, str] = {"c": "s", "s": "c", "d": "d", "h": "h"}

RANK_ORDER_MAP: Dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}

KNOWN_HAND_RANK_LABELS: Tuple[str, ...] = (
    "ROYAL FLUSH",
    "STRAIGHT FLUSH",
    "FOUR OF A KIND",
    "FULL HOUSE",
    "FLUSH",
    "STRAIGHT",
    "THREE OF A KIND",
    "TWO PAIR",
    "PAIR",
    "HIGH CARD",
)


@dataclass(frozen=True)
class CardSlotRead:
    """Detailed classification diagnostics for a single card slot."""

    slot: str
    card: str
    rank: Optional[str]
    rank_score: float
    suit: Optional[str]
    suit_score: float
    ink_color: str = "unknown"  # "red" | "black" | "grayscale" | "empty"


@dataclass
class CardValidationReport:
    """Full card extraction, 2D mini-widget cross-check, and GOP3 hand-rank sanity report."""

    hand: List[str]
    board: List[str]
    slot_reads: Dict[str, CardSlotRead] = field(default_factory=dict)
    mini_widget_visible: bool = False
    mini_colors: Tuple[str, str] = ("unknown", "unknown")
    mini_ocr_tokens: List[str] = field(default_factory=list)
    displayed_hand_rank: str = ""
    computed_hand_rank: str = ""
    hand_rank_matches: Optional[bool] = None
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def compute_made_hand_category(cards: Sequence[str]) -> str:
    """Compute GOP3-style made-hand category ('HIGH CARD', 'PAIR', ..., 'ROYAL FLUSH') for 2..7 cards."""
    valid = [c for c in cards if len(c) == 2 and c[0] in RANK_ORDER_MAP and c[1] in "cdhs"]
    if len(valid) < 2:
        return ""

    ranks = [RANK_ORDER_MAP[c[0]] for c in valid]
    suits = [c[1] for c in valid]
    rank_counts = Counter(ranks)
    suit_counts = Counter(suits)

    # Check flush & straight flush (requires >= 5 cards of one suit / sequential ranks)
    flush_suit = next((s for s, cnt in suit_counts.items() if cnt >= 5), None)

    def _has_straight(r_list: Sequence[int]) -> Tuple[bool, int]:
        uniq = sorted(set(r_list), reverse=True)
        if 14 in uniq:
            uniq.append(1)
        run = 1
        for i in range(1, len(uniq)):
            if uniq[i - 1] - uniq[i] == 1:
                run += 1
                if run >= 5:
                    return True, uniq[i - 4]
            else:
                run = 1
        return False, 0

    if flush_suit is not None:
        suited_ranks = [RANK_ORDER_MAP[c[0]] for c in valid if c[1] == flush_suit]
        is_sf, high_sf = _has_straight(suited_ranks)
        if is_sf:
            return "ROYAL FLUSH" if high_sf == 14 else "STRAIGHT FLUSH"

    freq_Desc = sorted(rank_counts.values(), reverse=True)
    if freq_Desc[0] >= 4:
        return "FOUR OF A KIND"
    if freq_Desc[0] == 3 and len(freq_Desc) > 1 and freq_Desc[1] >= 2:
        return "FULL HOUSE"
    if flush_suit is not None:
        return "FLUSH"

    is_st, _ = _has_straight(ranks)
    if is_st:
        return "STRAIGHT"
    if freq_Desc[0] == 3:
        return "THREE OF A KIND"
    if freq_Desc[0] == 2 and len(freq_Desc) > 1 and freq_Desc[1] == 2:
        return "TWO PAIR"
    if freq_Desc[0] == 2:
        return "PAIR"
    return "HIGH CARD"


def normalize_hand_rank_badge(raw_text: str) -> str:
    """Normalize OCR output from the GOP3 hand-rank badge ROI into a canonical category string."""
    if not raw_text:
        return ""
    cleaned = " ".join(raw_text.upper().replace("-", " ").split())
    for label in KNOWN_HAND_RANK_LABELS:
        if label in cleaned:
            return label
    # Fuzzy single-character OCR tolerances
    if "HIGH" in cleaned or "CARD" in cleaned:
        return "HIGH CARD"
    if "TWO" in cleaned and "PA" in cleaned:
        return "TWO PAIR"
    if "PA" in cleaned and "IR" in cleaned:
        return "PAIR"
    if "THREE" in cleaned or "KIND" in cleaned and "FOUR" not in cleaned:
        return "THREE OF A KIND"
    if "FULL" in cleaned or "HOUSE" in cleaned:
        return "FULL HOUSE"
    if "FOUR" in cleaned:
        return "FOUR OF A KIND"
    if "FLUSH" in cleaned:
        return "FLUSH"
    if "STRAIGHT" in cleaned:
        return "STRAIGHT"
    return ""


def _is_color_frame(game_window_image: np.ndarray) -> bool:
    """Return False for grayscale screenshots (either 2D arrays or 3-channel gray frames)."""
    if game_window_image.ndim == 2:
        return False
    b, g, r = game_window_image[:, :, 0], game_window_image[:, :, 1], game_window_image[:, :, 2]
    diff = np.abs(r.astype(np.int16) - g.astype(np.int16)) + np.abs(g.astype(np.int16) - b.astype(np.int16))
    return float(np.percentile(diff, 95)) > 12.0


def _detect_card_presence_and_ink_color(crop: np.ndarray, frame_is_color: bool) -> Tuple[bool, str]:
    """Check whether a white playing card occupies `crop`, and classify its ink color ('red'/'black')."""
    if crop.size == 0:
        return False, "empty"
    h, w = crop.shape[:2]
    core = crop[max(0, h // 8) : min(h, 7 * h // 8), max(0, w // 8) : min(w, 7 * w // 8)]
    if core.ndim == 2:
        white_frac = float(np.mean(core > 205))
        return (white_frac > 0.22), ("grayscale" if white_frac > 0.22 else "empty")

    min_ch = core.min(axis=2)
    max_ch = core.max(axis=2)
    white_mask = (min_ch > 200) & (max_ch > 215)
    white_frac = float(np.mean(white_mask))
    if white_frac < 0.22:
        return False, "empty"

    if not frame_is_color:
        return True, "grayscale"

    # Ink pixels sit inside the card face and have dark green/blue channels
    ink_mask = min_ch < 135
    if int(np.sum(ink_mask)) < 15:
        return True, "unknown"

    r_vals = core[:, :, 2][ink_mask].astype(np.float32)
    g_vals = core[:, :, 1][ink_mask].astype(np.float32)
    b_vals = core[:, :, 0][ink_mask].astype(np.float32)
    red_excess = float(np.percentile(r_vals - 0.5 * (g_vals + b_vals), 75))
    return True, ("red" if red_excess > 45.0 else "black")


class PokerCardValidatorV2:
    """High-accuracy card classifier + 2D mini-widget & GOP3 hand-rank cross-validator."""

    def __init__(
        self,
        layout: Optional[PokerLayout] = None,
        cards_dir: Path = CARDS_V2_DIR,
        ocr: Optional[PokerOCRV2] = None,
        logger: Optional[PokerV2Logger] = None,
        failure_capture: Optional[FailureCapture] = None,
        threshold: float = 0.55,
    ) -> None:
        self.layout = layout or PokerLayout()
        self.cards_dir = Path(cards_dir)
        self.ocr = ocr
        self.logger = logger
        self.failure_capture = failure_capture
        self.threshold = threshold
        self._templates_cache: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}

    def _load_group_templates(self, group: str, kind: str) -> Dict[str, np.ndarray]:
        """Load rank ('value') or suit ('rank') templates from `cards_v2` with hole-card suit fixes."""
        key = (group, kind)
        if key in self._templates_cache:
            return self._templates_cache[key]

        folder = self.cards_dir / group / kind
        loaded: Dict[str, np.ndarray] = {}
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if not p.is_file():
                    continue
                img = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                label = p.stem
                if len(label) != 1:
                    continue
                if kind == "rank" and group in ("left", "right"):
                    label = HOLE_CARD_SUIT_REMAP.get(label, label)
                loaded[label] = img

        self._templates_cache[key] = loaded
        return loaded

    def classify_slot(
        self,
        game_window_image: np.ndarray,
        coords: Rect,
        *,
        slot_name: str,
        group: str,
        frame_is_color: bool,
    ) -> CardSlotRead:
        """Classify a single card ROI using card-presence gating, `min(B,G,R)` ink contrast, and color-suit filtering."""
        crop = extract_roi(game_window_image, coords)
        present, ink_color = _detect_card_presence_and_ink_color(crop, frame_is_color)
        if not present:
            read = CardSlotRead(
                slot=slot_name,
                card="",
                rank=None,
                rank_score=0.0,
                suit=None,
                suit_score=0.0,
                ink_color="empty",
            )
            if self.logger is not None:
                self.logger.log_card_read(
                    slot=slot_name,
                    card="",
                    rank=None,
                    rank_score=0.0,
                    suit=None,
                    suit_score=0.0,
                    threshold=self.threshold,
                )
            return read

        min_gray = crop.min(axis=2) if crop.ndim == 3 else crop
        h, w = min_gray.shape[:2]

        # Split upper region for rank glyph and lower region for suit pip on board cards to avoid cross-matching
        if group == "flop":
            rank_region = cv.copyMakeBorder(min_gray[: int(h * 0.62), :], 6, 6, 6, 6, cv.BORDER_CONSTANT, value=255)
            suit_region = cv.copyMakeBorder(min_gray[int(h * 0.38) :, :], 6, 6, 6, 6, cv.BORDER_CONSTANT, value=255)
        else:
            rank_region = cv.copyMakeBorder(min_gray[: int(h * 0.68), :], 6, 6, 6, 6, cv.BORDER_CONSTANT, value=255)
            suit_region = cv.copyMakeBorder(min_gray[int(h * 0.32) :, :], 6, 6, 6, 6, cv.BORDER_CONSTANT, value=255)

        rank_templates = self._load_group_templates(group, "value")
        best_rank: Optional[str] = None
        best_rank_score = 0.0
        for label, tpl in rank_templates.items():
            sc = match_template_score(rank_region, tpl)
            if sc > best_rank_score:
                best_rank_score = sc
                best_rank = label

        suit_templates = self._load_group_templates(group, "rank")
        if ink_color == "red":
            allowed_suits = {"d", "h"}
        elif ink_color == "black":
            allowed_suits = {"c", "s"}
        else:
            allowed_suits = {"c", "d", "h", "s"}

        best_suit: Optional[str] = None
        best_suit_score = 0.0
        for label, tpl in suit_templates.items():
            if label not in allowed_suits:
                continue
            sc = match_template_score(suit_region, tpl)
            if sc > best_suit_score:
                best_suit_score = sc
                best_suit = label

        if best_rank_score < self.threshold:
            best_rank = None
        if best_suit_score < self.threshold:
            best_suit = None

        card_code = f"{best_rank}{best_suit}" if (best_rank and best_suit) else ""
        read = CardSlotRead(
            slot=slot_name,
            card=card_code,
            rank=best_rank,
            rank_score=best_rank_score,
            suit=best_suit,
            suit_score=best_suit_score,
            ink_color=ink_color,
        )
        if self.logger is not None:
            self.logger.log_card_read(
                slot=slot_name,
                card=card_code,
                rank=best_rank,
                rank_score=best_rank_score,
                suit=best_suit,
                suit_score=best_suit_score,
                threshold=self.threshold,
            )
        return read

    def inspect_mini_widget(
        self,
        game_window_image: np.ndarray,
        frame_is_color: bool,
    ) -> Tuple[bool, Tuple[str, str], List[str]]:
        """Inspect the bottom-right 2D hole-card summary widget if unobstructed."""
        h, w = game_window_image.shape[:2]
        (x1, y1), (x2, y2) = MINI_WIDGET_ROI
        if x2 > w or y2 > h:
            return False, ("unknown", "unknown"), []

        widget = extract_roi(game_window_image, MINI_WIDGET_ROI)
        min_ch = widget.min(axis=2) if widget.ndim == 3 else widget
        # Mini widget contains two bright white card faces occupying >35% of the widget area
        if float(np.mean(min_ch > 205)) < 0.32:
            return False, ("unknown", "unknown"), []

        mid = widget.shape[1] // 2
        left_half = widget[:, :mid]
        right_half = widget[:, mid:]
        _, c_left = _detect_card_presence_and_ink_color(left_half, frame_is_color)
        _, c_right = _detect_card_presence_and_ink_color(right_half, frame_is_color)

        tokens: List[str] = []
        if self.ocr is not None:
            res = self.ocr.read_text_roi(
                game_window_image,
                MINI_WIDGET_ROI,
                stage="mini_cards",
                allowlist="0123456789AJKQajkq",
                upscale=3.0,
            )
            tokens = [t for t, _ in res.detections]

        return True, (c_left, c_right), tokens

    def extract_and_validate(
        self,
        game_window_image: np.ndarray,
        *,
        mode: GameMode = GameMode.CASH_5MAX,
        check_hand_rank_badge: bool = True,
        record_on_failure: bool = True,
    ) -> CardValidationReport:
        """Extract Hero hand + board, cross-check 2D mini-cards & hand-rank badge, and capture errors."""
        profile: ModeProfile = get_mode_profile(mode)
        frame_is_color = _is_color_frame(game_window_image)

        slots_spec: Tuple[Tuple[str, Rect, str], ...] = (
            ("left", self.layout.left_card, "left"),
            ("right", self.layout.right_card, "right"),
            ("flop1", self.layout.flop1, "flop"),
            ("flop2", self.layout.flop2, "flop"),
            ("flop3", self.layout.flop3, "flop"),
            ("turn", self.layout.turn, "flop"),
            ("river", self.layout.river, "flop"),
        )

        slot_reads: Dict[str, CardSlotRead] = {}
        for name, coords, grp in slots_spec:
            slot_reads[name] = self.classify_slot(
                game_window_image,
                coords,
                slot_name=name,
                group=grp,
                frame_is_color=frame_is_color,
            )

        hand = [slot_reads["left"].card, slot_reads["right"].card]
        board = [
            slot_reads["flop1"].card,
            slot_reads["flop2"].card,
            slot_reads["flop3"].card,
            slot_reads["turn"].card,
            slot_reads["river"].card,
        ]

        warnings: List[str] = []
        errors: List[str] = []

        # 1) Basic card completeness, deck membership & duplicate checks
        if not all(hand):
            errors.append(f"Incomplete hero hole cards: {hand!r}")
        for c in [c for c in hand + board if c]:
            if c not in profile.deck:
                errors.append(f"Card {c!r} invalid for mode {mode.value}")

        non_empty_board = [c for c in board if c]
        if len(non_empty_board) not in (0, 3, 4, 5):
            errors.append(f"Invalid board card count ({len(non_empty_board)}): {board!r}")

        seen_gap = False
        for c in board:
            if not c:
                seen_gap = True
            elif seen_gap:
                errors.append(f"Gap in community board slots: {board!r}")
                break

        all_visible = [c for c in hand + board if c]
        if len(set(all_visible)) != len(all_visible):
            errors.append(f"Duplicate cards detected across hand+board: {all_visible!r}")

        # 2) Cross-check against bottom-right 2D mini-card widget (when visible/unobstructed)
        mini_vis, mini_colors, mini_tokens = self.inspect_mini_widget(game_window_image, frame_is_color)
        if mini_vis and frame_is_color and all(hand):
            for idx, slot_key in enumerate(("left", "right")):
                center_color = slot_reads[slot_key].ink_color
                mini_color = mini_colors[idx]
                if center_color in ("red", "black") and mini_color in ("red", "black") and center_color != mini_color:
                    warnings.append(
                        f"2D mini-widget color mismatch on {slot_key}: center={center_color} ({hand[idx]}) vs mini={mini_color}"
                    )

        # 3) Cross-check against GOP3's displayed made-hand category badge ('HIGH CARD', 'PAIR', ...)
        displayed_rank = ""
        computed_rank = compute_made_hand_category(all_visible) if len(hand) == 2 and all(hand) else ""
        rank_matches: Optional[bool] = None

        if check_hand_rank_badge and self.ocr is not None and computed_rank:
            badge_res = self.ocr.read_text_roi(
                game_window_image,
                HAND_RANK_BADGE_ROI,
                stage="hand_rank_badge",
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ ",
                upscale=3.0,
            )
            displayed_rank = normalize_hand_rank_badge(badge_res.chosen_text)
            if displayed_rank:
                rank_matches = displayed_rank == computed_rank
                if not rank_matches:
                    errors.append(
                        f"Hand-rank badge mismatch: GOP3 displays {displayed_rank!r} "
                        f"but cards {hand}+{non_empty_board} evaluate to {computed_rank!r}"
                    )

        if (errors or warnings) and self.logger is not None:
            for w_msg in warnings:
                self.logger.warning(f"[CARD_VALIDATOR] {w_msg}")
            for e_msg in errors:
                self.logger.error(f"[CARD_VALIDATOR] {e_msg}")

        if errors and record_on_failure and self.failure_capture is not None:
            anns: List[ROIAnnotation] = []
            for name, coords, _ in slots_spec:
                sr = slot_reads[name]
                anns.append(
                    ROIAnnotation(
                        label=name,
                        coords=coords,
                        text=f"{sr.card or '--'} ({sr.rank_score:.2f}/{sr.suit_score:.2f})",
                        color=COLOR_OK if sr.card or name in ("flop1", "flop2", "flop3", "turn", "river") else COLOR_FAIL,
                    )
                )
            anns.append(
                ROIAnnotation(
                    label="rank_badge",
                    coords=HAND_RANK_BADGE_ROI,
                    text=displayed_rank or "N/A",
                    color=COLOR_FAIL if rank_matches is False else COLOR_WARN,
                )
            )
            self.failure_capture.capture(
                stage="card_validation",
                error="; ".join(errors),
                game_window_image=game_window_image,
                annotations=anns,
                extra={
                    "hand": hand,
                    "board": board,
                    "displayed_hand_rank": displayed_rank,
                    "computed_hand_rank": computed_rank,
                    "mini_widget_visible": mini_vis,
                    "mini_colors": mini_colors,
                    "warnings": warnings,
                    "errors": errors,
                },
            )

        return CardValidationReport(
            hand=hand,
            board=board,
            slot_reads=slot_reads,
            mini_widget_visible=mini_vis,
            mini_colors=mini_colors,
            mini_ocr_tokens=mini_tokens,
            displayed_hand_rank=displayed_rank,
            computed_hand_rank=computed_rank,
            hand_rank_matches=rank_matches,
            warnings=warnings,
            errors=errors,
        )
