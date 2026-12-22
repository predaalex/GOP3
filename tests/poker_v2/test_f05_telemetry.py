"""Tests for Feature 05: Rich Table Telemetry (Dealer D puck, seat occupancy, stacks, bet pills, action badges)."""

from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from gop3.config import PROJECT_ROOT
from gop3.games.poker.v2.logging_utils import PokerV2Logger
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2
from gop3.games.poker.v2.state import HERO_SEAT_ID, OpponentAction, Position, Street
from gop3.games.poker.v2.telemetry import HERO_DEALER_ZONE_ROI, SEAT_ROIS, PokerTelemetryExtractorV2

TABLE_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "poker_table"
BUTTON_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "poker_buttons"


@pytest.fixture(scope="module")
def shared_telemetry() -> PokerTelemetryExtractorV2:
    ocr = PokerOCRV2()
    return PokerTelemetryExtractorV2(ocr=ocr)


def test_telemetry_filters_empty_chair_ghost_cards_on_3051478(
    shared_telemetry: PokerTelemetryExtractorV2,
    tmp_path: Path,
) -> None:
    """In 3051478_400000_0.png, Seat 1 (top-right) is an empty chair with leftover cards + (D) puck."""
    img = cv.imread(str(TABLE_FIXTURES_DIR / "3051478_400000_0.png"))
    assert img is not None

    logger = PokerV2Logger(log_dir=tmp_path / "logs", debug=True, console=False)
    shared_telemetry.logger = logger
    try:
        state = shared_telemetry.extract_full_state(img, record_on_failure=False)
    finally:
        shared_telemetry.logger = None
        logger.close()

    assert state.is_ready_for_decision
    assert state.street == Street.TURN
    assert state.hand == ["As", "Th"]
    assert state.board == ["8c", "6h", "3s", "3d", ""]
    assert state.dealer_seat == 1
    # Seat 0 folded earlier (has_cards=False, occupied=True); Seat 1 is an empty chair with ghost cards
    # -> v1 counted 3 opponents (including empty Seat 1!), whereas v2 counts the exact 2 live opponents (Seats 2 & 3)!
    assert state.seats[0].is_occupied is True
    assert state.seats[0].has_cards is False
    assert state.seats[1].has_cards is True
    assert state.seats[1].is_occupied is False
    assert state.opponents == 2
    assert state.seats[2].last_action == OpponentAction.CHECK
    assert state.seats[2].stack == 1_439_192
    assert state.seats[3].stack == 400_000


def test_telemetry_extracts_stacks_bets_actions_and_position_on_1177942(
    shared_telemetry: PokerTelemetryExtractorV2,
) -> None:
    """In 1177942_125k_62500.png: 4 active opponents, Seat 1 is (D), Seat 2 ('007') raised to 75,000, BB=12,500."""
    img = cv.imread(str(TABLE_FIXTURES_DIR / "1177942_125k_62500.png"))
    assert img is not None

    state = shared_telemetry.extract_full_state(img, record_on_failure=False)
    assert state.is_ready_for_decision
    assert state.street == Street.PREFLOP
    assert state.dealer_seat == 1
    # Clockwise from Seat 1 (BTN): Seat 2 = SB, Hero (4) = BB, Seat 3 = UTG, Seat 0 = CO
    assert state.hero_position == Position.BB
    assert state.opponents == 4
    assert state.hero_street_bet == 12_500
    assert state.inferred_bb == 12_500
    assert state.seats[2].street_bet == 75_000
    assert state.seats[2].stack == 550_000
    assert state.seats[2].last_action == OpponentAction.RAISE
    assert state.seats[0].last_action == OpponentAction.CALL
    assert state.seats[3].last_action == OpponentAction.CALL


def test_telemetry_short_stack_all_in_and_folded_seat_on_53684_and_button_fixture(
    shared_telemetry: PokerTelemetryExtractorV2,
) -> None:
    """In 53684_9600_7200.png: Seat 2 ('Pepaki') is ALL IN (stack=0, bet=8,000), Seat 3 ('Marco') has 3,900."""
    img = cv.imread(str(TABLE_FIXTURES_DIR / "53684_9600_7200.png"))
    assert img is not None

    state = shared_telemetry.extract_full_state(img, record_on_failure=False)
    assert state.is_ready_for_decision
    assert state.dealer_seat == 3  # Marco has (D)
    assert state.opponents == 2
    assert state.seats[0].is_occupied is False
    assert state.seats[1].is_occupied is False
    assert state.seats[2].last_action == OpponentAction.ALL_IN
    assert state.seats[2].stack == 0
    assert state.seats[2].street_bet == 8_000
    assert state.seats[3].stack == 3_900
    assert state.inferred_bb == 800
    # True effective stack is capped by Marco's 3,900 + 7,200 call = 11,100 (much smaller than Hero's 53,684!)
    assert state.effective_stack == 11_100

    # In raise_1797357121529.png: Seat 0 ('Joe') is occupied with FOLD badge -> not counted as active!
    btn_img = cv.imread(str(BUTTON_FIXTURES_DIR / "raise_1797357121529.png"))
    assert btn_img is not None
    btn_state = shared_telemetry.extract_full_state(btn_img, record_on_failure=False)
    assert btn_state.seats[0].is_occupied is True
    assert btn_state.seats[0].last_action == OpponentAction.FOLD
    assert not btn_state.seats[0].is_active_in_hand
    assert btn_state.opponents == 2
    assert btn_state.hero_is_dealer is False
    assert btn_state.dealer_seat == 3


def test_telemetry_hero_dealer_button_and_heads_up_on_980000(
    shared_telemetry: PokerTelemetryExtractorV2,
) -> None:
    """In 980000_40000_0__first.png (grayscale heads-up): Hero is (D)/BTN, BB=20,000, 1 opponent."""
    img = cv.imread(str(TABLE_FIXTURES_DIR / "980000_40000_0__first.png"))
    assert img is not None

    state = shared_telemetry.extract_full_state(img, record_on_failure=False)
    assert state.is_ready_for_decision
    assert state.dealer_seat == HERO_SEAT_ID
    assert state.hero_is_dealer is True
    assert state.hero_position == Position.BTN
    assert state.opponents == 1
    assert state.hero_street_bet == 20_000
    assert state.inferred_bb == 20_000


def test_detect_dealer_seat_handles_shifted_puck_near_every_seat(
    shared_telemetry: PokerTelemetryExtractorV2,
) -> None:
    """Table-wide search + nearest-seat anchor finds `(D)` across all 5 seats even if shifted outside the ROI."""
    tpl = shared_telemetry.dealer_template
    assert tpl is not None
    th, tw = tpl.shape[:2]

    anchors = [(s.seat_id, s.dealer_zone) for s in SEAT_ROIS] + [(HERO_SEAT_ID, HERO_DEALER_ZONE_ROI)]
    for expected_seat, ((zx1, zy1), (zx2, zy2)) in anchors:
        canvas = np.full((942, 1624), 40, dtype=np.uint8)
        # Shift 50px right/down to simulate a layout/theme offset outside the nominal box
        cx = int(0.5 * (zx1 + zx2)) + 50
        cy = int(0.5 * (zy1 + zy2)) + 50
        x1 = cx - tw // 2
        y1 = cy - th // 2
        canvas[y1 : y1 + th, x1 : x1 + tw] = tpl

        seat, score = shared_telemetry.detect_dealer_seat(canvas)
        assert seat == expected_seat
        assert score > 0.99
