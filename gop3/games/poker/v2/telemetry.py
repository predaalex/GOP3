"""Rich GOP3 table telemetry extractor: dealer (D) puck, seat occupancy, stacks, bet pills, and action badges."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from gop3.config import PLAYER_DETECTION_DIR, PokerLayout, Rect
from gop3.core.capture import to_grayscale
from gop3.core.ocr import parse_chip_amount
from gop3.core.vision import extract_roi, match_template_score
from gop3.games.poker.v2.card_validator import PokerCardValidatorV2, _is_color_frame
from gop3.games.poker.v2.logging_utils import (
    COLOR_INFO,
    COLOR_OK,
    COLOR_WARN,
    FailureCapture,
    PokerV2Logger,
    ROIAnnotation,
)
from gop3.games.poker.v2.modes import GameMode
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2
from gop3.games.poker.v2.state import (
    HERO_SEAT_ID,
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
    Street,
)

V2_TEMPLATES_DIR: Path = Path(__file__).resolve().parent / "templates"

# Clockwise seat order around the 5-max GOP3 table:
# Seat 3 (Bottom-Left) -> Seat 0 (Top-Left) -> Seat 1 (Top-Right) -> Seat 2 (Bottom-Right) -> Seat 4 (Hero)
CLOCKWISE_SEAT_RING: Tuple[int, ...] = (3, 0, 1, 2, HERO_SEAT_ID)


@dataclass(frozen=True)
class SeatROIs:
    """Screen ROI layout (relative to 1624x942 GOP3 window) for one opponent seat."""

    seat_id: int
    cards: Rect
    title: Rect
    name: Rect
    level_badge: Rect
    stack: Rect
    action_badge: Rect
    bet_pill: Rect
    dealer_zone: Rect


SEAT_ROIS: Tuple[SeatROIs, ...] = (
    # Seat 0: Top-Left
    SeatROIs(
        seat_id=0,
        cards=((470, 260), (560, 380)),
        title=((410, 112), (565, 154)),
        name=((414, 148), (538, 180)),
        level_badge=((536, 148), (580, 180)),
        stack=((414, 173), (558, 208)),
        action_badge=((352, 204), (465, 246)),
        bet_pill=((515, 282), (655, 355)),
        dealer_zone=((490, 220), (582, 308)),
    ),
    # Seat 1: Top-Right
    SeatROIs(
        seat_id=1,
        cards=((1060, 260), (1160, 390)),
        title=((1075, 108), (1268, 154)),
        name=((1098, 148), (1222, 180)),
        level_badge=((1220, 148), (1268, 180)),
        stack=((1098, 173), (1245, 208)),
        action_badge=((1035, 204), (1150, 246)),
        bet_pill=((960, 282), (1095, 355)),
        dealer_zone=((1102, 330), (1192, 420)),
    ),
    # Seat 2: Bottom-Right
    SeatROIs(
        seat_id=2,
        cards=((1030, 500), (1130, 610)),
        title=((1240, 480), (1415, 524)),
        name=((1248, 517), (1374, 549)),
        level_badge=((1372, 517), (1418, 549)),
        stack=((1248, 544), (1395, 578)),
        action_badge=((1175, 573), (1305, 616)),
        bet_pill=((970, 485), (1105, 562)),
        dealer_zone=((1007, 563), (1097, 653)),
    ),
    # Seat 3: Bottom-Left
    SeatROIs(
        seat_id=3,
        cards=((490, 500), (590, 610)),
        title=((265, 484), (430, 524)),
        name=((270, 517), (395, 549)),
        level_badge=((394, 517), (438, 549)),
        stack=((270, 544), (412, 578)),
        action_badge=((208, 573), (325, 616)),
        bet_pill=((520, 485), (655, 562)),
        dealer_zone=((445, 464), (535, 554)),
    ),
)

HERO_BET_PILL_ROI: Rect = ((745, 505), (875, 560))
HERO_DEALER_ZONE_ROI: Rect = ((670, 587), (760, 677))
DEALER_TABLE_SEARCH_ROI: Rect = ((340, 200), (1300, 700))
DEALER_MAX_ANCHOR_DIST_PX: float = 220.0


_ALL_IN_BADGE_RE = re.compile(r"A[LI1]{1,2}\s*[IY1LM]N")


def parse_opponent_action_badge(raw_text: str) -> OpponentAction:
    """Map noisy OCR text under a seat nameplate into an `OpponentAction`."""
    if not raw_text:
        return OpponentAction.NONE
    up = " ".join(raw_text.upper().replace("-", " ").replace("~", "").split())
    if _ALL_IN_BADGE_RE.search(up):
        return OpponentAction.ALL_IN
    if "ALL" in up and any(tok in up for tok in ("IN", "1N", "IM", "YN")):
        return OpponentAction.ALL_IN
    if "ALLIN" in up:
        return OpponentAction.ALL_IN
    if "FOLD" in up or "F0LD" in up:
        return OpponentAction.FOLD
    if "RAISE" in up or "RA1SE" in up or "BET" in up:
        return OpponentAction.RAISE
    if "CHECK" in up or "CHFCK" in up:
        return OpponentAction.CHECK
    if "CALL" in up or "CAIL" in up:
        return OpponentAction.CALL
    return OpponentAction.NONE


def resolve_hero_position_and_players_behind(
    dealer_seat: Optional[int],
    occupied_seat_ids: Sequence[int],
    active_opponent_seat_ids: Sequence[int],
    all_in_opponent_seat_ids: Sequence[int],
    street: Street,
) -> Tuple[Position, int]:
    """Resolve Hero's 5-max position and how many active non-all-in opponents act after Hero this street."""
    if dealer_seat is None or dealer_seat not in CLOCKWISE_SEAT_RING:
        return Position.UNKNOWN, len(active_opponent_seat_ids)

    occ_set = set(occupied_seat_ids) | {HERO_SEAT_ID, dealer_seat}
    d_idx = CLOCKWISE_SEAT_RING.index(dealer_seat)
    rotated = CLOCKWISE_SEAT_RING[d_idx:] + CLOCKWISE_SEAT_RING[:d_idx]
    ring = [s for s in rotated if s in occ_set]

    n = len(ring)
    if HERO_SEAT_ID not in ring or n < 2:
        return Position.UNKNOWN, len(active_opponent_seat_ids)

    pos_maps: Dict[int, Tuple[Position, ...]] = {
        2: (Position.BTN, Position.BB),
        3: (Position.BTN, Position.SB, Position.BB),
        4: (Position.BTN, Position.SB, Position.BB, Position.CO),
        5: (Position.BTN, Position.SB, Position.BB, Position.UTG, Position.CO),
    }
    labels = pos_maps.get(min(5, n), pos_maps[5])
    hero_idx = ring.index(HERO_SEAT_ID)
    hero_pos = labels[hero_idx]

    # Determine acting sequence for the current street
    if street == Street.PREFLOP:
        if n == 2:
            acting_order = [ring[0], ring[1]]  # Heads-up: BTN/SB acts first, BB acts last
        else:
            # Preflop starts immediately after BB (index 2): UTG -> CO -> BTN -> SB -> BB
            acting_order = ring[3:] + ring[:3]
    else:
        # Postflop starts immediately after BTN (index 0): SB -> BB -> UTG -> CO -> BTN
        acting_order = ring[1:] + [ring[0]]

    can_still_act = set(active_opponent_seat_ids) - set(all_in_opponent_seat_ids)
    hero_act_pos = acting_order.index(HERO_SEAT_ID)
    seats_after_hero = acting_order[hero_act_pos + 1 :]
    players_behind = sum(1 for s in seats_after_hero if s in can_still_act)
    return hero_pos, players_behind


def infer_big_blind_and_min_raise(
    *,
    street: Street,
    pot: Optional[int],
    call_amount: Optional[int],
    my_money: Optional[int],
    hero_street_bet: Optional[int],
    seat_bets: Sequence[Optional[int]],
    known_bb: Optional[int] = None,
    hero_position: Position = Position.UNKNOWN,
    seat_actions: Optional[Sequence[OpponentAction]] = None,
    fixed_bb: Optional[int] = None,
) -> Tuple[int, int]:
    """Infer table Big Blind (`BB`) and legal minimum raise increment (`R` above `call_amount`)."""
    all_nonzero_pills = [int(b) for b in list(seat_bets) + [hero_street_bet] if b is not None and b > 0]
    pills = sorted(set(all_nonzero_pills))
    bb: Optional[int] = None

    if fixed_bb is not None and fixed_bb > 0:
        bb = int(fixed_bb)
    elif street == Street.PREFLOP and pills:
        if (
            hero_position == Position.BB
            and hero_street_bet is not None
            and hero_street_bet > 0
            and hero_street_bet == pills[0]
        ):
            bb = int(hero_street_bet)
        elif (
            hero_position == Position.SB
            and hero_street_bet is not None
            and hero_street_bet > 0
            and (2 * hero_street_bet) in pills
        ):
            bb = int(2 * hero_street_bet)
        elif len(pills) >= 2 and pills[1] == 2 * pills[0]:
            p0_count = sum(1 for b in all_nonzero_pills if b == pills[0])
            p1_has_raise_badge = False
            if seat_actions is not None:
                p1_has_raise_badge = any(
                    b == pills[1] and act in (OpponentAction.RAISE, OpponentAction.ALL_IN)
                    for b, act in zip(seat_bets, seat_actions)
                )
            if p0_count == 1 and not p1_has_raise_badge:
                bb = pills[1]
            else:
                bb = pills[0]
        else:
            bb = pills[0]
    elif known_bb is not None and known_bb > 0:
        bb = int(known_bb)
    elif street == Street.PREFLOP and call_amount and call_amount > 0:
        bb = int(call_amount)
    elif pot and pot > 0:
        # Conservative postflop fallback (~1/6th of pot rounded to clean chip unit)
        raw_est = max(100, pot // 6)
        magnitude = 10 ** max(1, len(str(raw_est)) - 2)
        bb = max(100, (raw_est // magnitude) * magnitude)
    else:
        bb = 800

    call_val = max(0, call_amount or 0)
    stack_val = max(0, my_money or 0)
    max_extra = max(0, stack_val - call_val)

    if call_val == 0:
        min_raise = min(bb, max_extra) if max_extra > 0 else 0
    else:
        # Standard NLHE min-raise increment is at least the size of the previous bet/raise increment (>= BB)
        highest_pill = max(pills) if pills else call_val
        hero_put = hero_street_bet or 0
        total_facing = max(call_val + hero_put, highest_pill)
        raise_inc = max(bb, call_val, total_facing - hero_put)
        min_raise = min(raise_inc, max_extra) if max_extra > 0 else 0

    return int(bb), int(min_raise)


def _has_bet_pill_graphic(crop_bgr: np.ndarray) -> bool:
    """Contrast-based pre-filter detecting bright, red (ALL IN), and dimmed (FOLD) bet pills while rejecting flat felt."""
    if crop_bgr.size == 0:
        return False
    gray = to_grayscale(crop_bgr)
    p98_p2 = float(np.percentile(gray, 98) - np.percentile(gray, 2))
    std = float(np.std(gray))
    return p98_p2 >= 90.0 and std >= 22.0


class PokerTelemetryExtractorV2:
    """Extracts complete `RichTableState` (core OCR + validated cards + dealer D + 4 opponent seats)."""

    def __init__(
        self,
        layout: Optional[PokerLayout] = None,
        player_detection_dir: Path = PLAYER_DETECTION_DIR,
        v2_templates_dir: Path = V2_TEMPLATES_DIR,
        ocr: Optional[PokerOCRV2] = None,
        card_validator: Optional[PokerCardValidatorV2] = None,
        logger: Optional[PokerV2Logger] = None,
        failure_capture: Optional[FailureCapture] = None,
        card_back_threshold: float = 0.60,
        dealer_threshold: float = 0.58,
    ) -> None:
        self.layout = layout or PokerLayout()
        self.player_detection_dir = Path(player_detection_dir)
        self.v2_templates_dir = Path(v2_templates_dir)
        self.logger = logger
        self.failure_capture = failure_capture
        self.ocr = ocr or PokerOCRV2(layout=self.layout, logger=logger, failure_capture=failure_capture)
        self.card_validator = card_validator or PokerCardValidatorV2(
            layout=self.layout,
            ocr=self.ocr,
            logger=logger,
            failure_capture=failure_capture,
        )
        self.card_back_threshold = card_back_threshold
        self.dealer_threshold = dealer_threshold
        self._card_back_templates: Optional[List[np.ndarray]] = None
        self._dealer_template: Optional[np.ndarray] = None

    @property
    def card_back_templates(self) -> List[np.ndarray]:
        if self._card_back_templates is None:
            tpls = [
                cv.imread(str(p), cv.IMREAD_GRAYSCALE)
                for p in sorted(self.player_detection_dir.iterdir())
                if p.is_file()
            ]
            self._card_back_templates = [t for t in tpls if t is not None]
        return self._card_back_templates

    @property
    def dealer_template(self) -> Optional[np.ndarray]:
        if self._dealer_template is None:
            p = self.v2_templates_dir / "dealer_puck.png"
            if p.is_file():
                self._dealer_template = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
        return self._dealer_template

    def detect_dealer_seat(self, game_window_image: np.ndarray) -> Tuple[Optional[int], float]:
        """Locate which seat (0..3 or 4=Hero) holds the `(D)` dealer button puck via table-wide search."""
        tpl = self.dealer_template
        if tpl is None:
            return None, 0.0
        gray = to_grayscale(game_window_image)
        h, w = gray.shape[:2]
        th, tw = tpl.shape[:2]

        (rx1, ry1), (rx2, ry2) = DEALER_TABLE_SEARCH_ROI
        x1 = max(0, rx1)
        y1 = max(0, ry1)
        x2 = min(w, rx2)
        y2 = min(h, ry2)
        search_crop = gray[y1:y2, x1:x2]
        if search_crop.shape[0] < th or search_crop.shape[1] < tw:
            return None, 0.0

        res = cv.matchTemplate(search_crop, tpl, cv.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv.minMaxLoc(res)
        best_score = float(max_val)
        cx = x1 + max_loc[0] + tw // 2
        cy = y1 + max_loc[1] + th // 2

        if best_score < self.dealer_threshold:
            if self.logger is not None:
                self.logger.debug(
                    f"[DEALER] Not detected above {self.dealer_threshold:.2f} (peak={best_score:.3f}, pos=({cx}, {cy}))"
                )
            return None, best_score

        zones: List[Tuple[int, Rect]] = [(s.seat_id, s.dealer_zone) for s in SEAT_ROIS] + [
            (HERO_SEAT_ID, HERO_DEALER_ZONE_ROI)
        ]
        best_seat: Optional[int] = None
        min_dist = float("inf")
        for seat_id, ((zx1, zy1), (zx2, zy2)) in zones:
            zcx = 0.5 * (zx1 + zx2)
            zcy = 0.5 * (zy1 + zy2)
            dist = math.hypot(cx - zcx, cy - zcy)
            if dist < min_dist:
                min_dist = dist
                best_seat = seat_id

        if min_dist > DEALER_MAX_ANCHOR_DIST_PX or best_seat is None:
            if self.logger is not None:
                self.logger.debug(
                    f"[DEALER] Peak rejected as stray (score={best_score:.3f}, pos=({cx}, {cy}), dist={min_dist:.1f}px)"
                )
            return None, best_score

        if self.logger is not None:
            self.logger.debug(
                f"[DEALER] Detected at seat={best_seat} (score={best_score:.3f}, pos=({cx}, {cy}), dist={min_dist:.1f}px)"
            )
        return best_seat, best_score

    def _is_seat_nameplate_present(
        self,
        game_window_image: np.ndarray,
        gray_window: np.ndarray,
        rois: SeatROIs,
        frame_is_color: bool,
    ) -> bool:
        """Fast pixel pre-filter distinguishing an occupied nameplate (bright or dimmed-folded) from an empty chair."""
        stack_gray = extract_roi(gray_window, rois.stack)
        if stack_gray.size > 0 and float(np.mean(stack_gray > 160)) > 0.08:
            return True
        if frame_is_color:
            lvl = extract_roi(game_window_image, rois.level_badge)
            if lvl.size > 0 and lvl.ndim == 3:
                rg_diff = lvl[:, :, 2].astype(np.int16) - lvl[:, :, 1].astype(np.int16)
                if float(np.percentile(rg_diff, 85)) > 70.0:
                    return True
        return False

    def _read_optional_bet_pill(
        self,
        game_window_image: np.ndarray,
        roi: Rect,
        stage: str,
    ) -> Optional[int]:
        crop = extract_roi(game_window_image, roi)
        if not _has_bet_pill_graphic(crop):
            return None
        res = self.ocr.read_chip_roi(
            game_window_image,
            roi,
            stage=stage,
            threshold_first=False,
            thresh_min_val=175,
            allow_suffixes_primary=True,
            record_on_failure=False,
        )
        return int(res.value) if isinstance(res.value, int) else None

    def extract_seats(
        self,
        game_window_image: np.ndarray,
        dealer_seat: Optional[int],
    ) -> List[SeatTelemetry]:
        """Extract occupancy, card backs, stacks, names, titles, street bets, and action badges for seats 0..3."""
        gray = to_grayscale(game_window_image)
        frame_is_color = _is_color_frame(game_window_image)
        seats: List[SeatTelemetry] = []

        for rois in SEAT_ROIS:
            sid = rois.seat_id
            card_crop = extract_roi(gray, rois.cards)
            peak_card_score = max(
                (match_template_score(card_crop, tpl) for tpl in self.card_back_templates),
                default=0.0,
            )
            has_cards = peak_card_score > self.card_back_threshold

            occupied = self._is_seat_nameplate_present(
                game_window_image,
                gray,
                rois,
                frame_is_color=frame_is_color,
            )

            stack_val: Optional[int] = None
            name_str = ""
            title_str = ""
            action_enum = OpponentAction.NONE
            bet_val: Optional[int] = None
            raw_map: Dict[str, str] = {}

            if occupied:
                stack_res = self.ocr.read_chip_roi(
                    game_window_image,
                    rois.stack,
                    stage=f"seat{sid}_stack",
                    threshold_first=False,
                    thresh_min_val=200,
                    allow_suffixes_primary=False,
                    record_on_failure=False,
                )
                stack_val = int(stack_res.value) if isinstance(stack_res.value, int) else None

                name_res = self.ocr.read_text_roi(
                    game_window_image,
                    rois.name,
                    stage=f"seat{sid}_name",
                    upscale=2.0,
                )
                name_str = name_res.chosen_text.strip()
                raw_map["stack"] = stack_res.chosen_text
                raw_map["name"] = name_str

                title_res = self.ocr.read_text_roi(
                    game_window_image,
                    rois.title,
                    stage=f"seat{sid}_title",
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ+ ",
                    upscale=2.0,
                )
                title_str = title_res.chosen_text.strip()
                raw_map["title"] = title_str

                act_res = self.ocr.read_text_roi(
                    game_window_image,
                    rois.action_badge,
                    stage=f"seat{sid}_action",
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ10~ ",
                    upscale=3.0,
                )
                action_enum = parse_opponent_action_badge(act_res.chosen_text)
                raw_map["action"] = act_res.chosen_text

                bet_val = self._read_optional_bet_pill(
                    game_window_image,
                    rois.bet_pill,
                    stage=f"seat{sid}_bet",
                )
                if bet_val is not None:
                    raw_map["bet"] = str(bet_val)

                # Fallback when a bright hat/avatar completely occludes the "ALL IN" badge text.
                if (
                    action_enum == OpponentAction.NONE
                    and has_cards
                    and stack_val == 0
                    and bet_val is not None
                    and bet_val > 0
                ):
                    action_enum = OpponentAction.ALL_IN

            seat = SeatTelemetry(
                seat_id=sid,
                is_occupied=occupied,
                has_cards=has_cards,
                card_score=peak_card_score,
                is_dealer=(dealer_seat == sid),
                name=name_str if occupied else "",
                title=title_str,
                stack=stack_val if occupied else None,
                street_bet=bet_val,
                last_action=action_enum,
                raw_ocr=raw_map,
            )
            if self.logger is not None:
                self.logger.log_seat_telemetry(
                    seat_id=sid,
                    occupied=occupied,
                    has_cards=has_cards,
                    card_score=peak_card_score,
                    is_dealer=seat.is_dealer,
                    name=seat.name,
                    stack=seat.stack,
                    street_bet=seat.street_bet,
                    action=seat.last_action.value,
                )
            seats.append(seat)

        return seats

    def extract_full_state(
        self,
        game_window_image: np.ndarray,
        *,
        mode: GameMode = GameMode.CASH_5MAX,
        known_bb: Optional[int] = None,
        fixed_bb: Optional[int] = None,
        record_on_failure: bool = True,
    ) -> RichTableState:
        """Extract complete `RichTableState` with full debug logging and FailureCapture protection."""
        mm_res = self.ocr.extract_my_money(game_window_image, record_on_failure=record_on_failure)
        pot_res = self.ocr.extract_pot(game_window_image, record_on_failure=record_on_failure)
        my_money = int(mm_res.value) if isinstance(mm_res.value, int) else None
        pot = int(pot_res.value) if isinstance(pot_res.value, int) else None

        call_res = self.ocr.extract_call(
            game_window_image,
            known_my_money=my_money,
            record_on_failure=record_on_failure,
        )
        call_amount = int(call_res.value) if isinstance(call_res.value, int) else None

        card_report = self.card_validator.extract_and_validate(
            game_window_image,
            mode=mode,
            check_hand_rank_badge=True,
            record_on_failure=record_on_failure,
        )

        dealer_seat, dealer_score = self.detect_dealer_seat(game_window_image)
        seats = self.extract_seats(game_window_image, dealer_seat=dealer_seat)
        hero_bet = self._read_optional_bet_pill(game_window_image, HERO_BET_PILL_ROI, stage="hero_bet")

        active_opp_ids = [s.seat_id for s in seats if s.is_active_in_hand]
        occupied_ids = [s.seat_id for s in seats if s.is_occupied]
        all_in_ids = [
            s.seat_id
            for s in seats
            if s.is_active_in_hand and (s.last_action == OpponentAction.ALL_IN or s.stack == 0)
        ]

        # Build preliminary state to resolve street, position & BB
        state = RichTableState(
            mode=mode,
            my_money=my_money,
            pot=pot,
            call_amount=call_amount,
            hand=card_report.hand,
            mini_hand=card_report.mini_ocr_tokens,
            hand_rank_label=card_report.displayed_hand_rank or card_report.computed_hand_rank,
            board=card_report.board,
            opponents=len(active_opp_ids),
            hero_street_bet=hero_bet,
            hero_is_dealer=(dealer_seat == HERO_SEAT_ID),
            dealer_seat=dealer_seat,
            seats=seats,
            card_scores={
                k: (round(v.rank_score, 3), round(v.suit_score, 3))
                for k, v in card_report.slot_reads.items()
            },
            ocr_confidences={
                "my_money": round(mm_res.confidence, 3),
                "pot": round(pot_res.confidence, 3),
                "call": round(call_res.confidence, 3),
                "dealer": round(dealer_score, 3),
            },
            raw_ocr={
                "my_money": mm_res.chosen_text,
                "pot": pot_res.chosen_text,
                "call": call_res.chosen_text,
            },
        )

        hero_pos, players_behind = resolve_hero_position_and_players_behind(
            dealer_seat=dealer_seat,
            occupied_seat_ids=occupied_ids,
            active_opponent_seat_ids=active_opp_ids,
            all_in_opponent_seat_ids=all_in_ids,
            street=state.street,
        )
        state.hero_position = hero_pos
        state.players_behind = players_behind

        bb, min_raise = infer_big_blind_and_min_raise(
            street=state.street,
            pot=pot,
            call_amount=call_amount,
            my_money=my_money,
            hero_street_bet=hero_bet,
            seat_bets=[s.street_bet for s in seats],
            known_bb=known_bb,
            hero_position=hero_pos,
            seat_actions=[s.last_action for s in seats],
            fixed_bb=fixed_bb,
        )
        state.inferred_bb = bb
        state.min_raise = min_raise
        state.validate()
        for err in card_report.errors:
            if err not in state.validation_errors:
                state.validation_errors.append(err)

        if self.logger is not None:
            self.logger.info(
                f"[TELEMETRY] street={state.street.value} pos={state.hero_position.value} "
                f"(D={dealer_seat}, behind={players_behind}) hand={state.hand} board={[c for c in state.board if c]} "
                f"opps={state.opponents} pot={pot} call={call_amount} stack={my_money} "
                f"eff={state.effective_stack} bb={bb} spr={f'{state.spr:.2f}' if state.spr is not None else 'n/a'}"
            )
        return state
