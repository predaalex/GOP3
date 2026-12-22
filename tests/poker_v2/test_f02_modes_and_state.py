"""Tests for Feature 02: Multi-mode strategy profiles & rich state models."""

from __future__ import annotations

from gop3.games.poker.models import PokerTableState
from gop3.games.poker.v2.modes import GameMode, get_mode_profile
from gop3.games.poker.v2.state import (
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
    Street,
    infer_street,
)


def test_game_mode_profiles_and_decks() -> None:
    cash = get_mode_profile("cash_5max")
    assert cash.mode == GameMode.CASH_5MAX
    assert cash.max_seats == 5
    assert cash.reloadable_chips is True
    assert cash.icm_risk_aversion == 0.0
    assert len(cash.deck) == 52
    assert cash.fully_tuned is True

    royal = get_mode_profile(GameMode.ROYAL_POKER)
    assert len(royal.deck) == 20
    assert royal.is_short_deck is True
    assert "9s" not in royal.deck
    assert "Ts" in royal.deck

    spin = get_mode_profile(GameMode.SPIN_AND_PLAY)
    assert spin.max_seats == 3
    assert spin.reloadable_chips is False


def test_street_inference_and_validation() -> None:
    assert infer_street(["", "", "", "", ""]) == Street.PREFLOP
    assert infer_street(["Qd", "5d", "Ks", "", ""]) == Street.FLOP
    assert infer_street(["8c", "6h", "3s", "3d", ""]) == Street.TURN
    assert infer_street(["8c", "6h", "3s", "3d", "Ah"]) == Street.RIVER
    # Partial 2-card mid-deal animation is INVALID
    assert infer_street(["Qd", "5d", "", "", ""]) == Street.INVALID

    # Duplicate card detection
    bad_dup = RichTableState(
        my_money=100_000,
        pot=20_000,
        call_amount=5_000,
        hand=["As", "Kh"],
        board=["As", "5d", "2c", "", ""],
    )
    assert not bad_dup.is_ready_for_decision
    assert any("Duplicate card" in e for e in bad_dup.validation_errors)

    # Non-contiguous board slot gap detection
    bad_gap = RichTableState(
        my_money=100_000,
        pot=20_000,
        call_amount=0,
        hand=["As", "Kh"],
        board=["", "5d", "2c", "Jh", ""],
    )
    assert not bad_gap.is_ready_for_decision
    assert any("Non-contiguous" in e for e in bad_gap.validation_errors)

    # Royal poker rejects low card '2s'
    bad_royal = RichTableState(
        mode=GameMode.ROYAL_POKER,
        my_money=100_000,
        pot=20_000,
        call_amount=0,
        hand=["As", "2s"],
        board=["", "", "", "", ""],
    )
    assert not bad_royal.is_ready_for_decision


def test_effective_stack_spr_and_empty_seat_filtering() -> None:
    # Mirrors real GOP3 fixture 53684_9600_7200.png + ghost-card empty seat in 3051478_400000_0.png
    seats = [
        SeatTelemetry(seat_id=0, is_occupied=False, has_cards=True, stack=None),  # vacated chair with ghost cards
        SeatTelemetry(seat_id=1, is_occupied=True, has_cards=False, last_action=OpponentAction.FOLD, stack=39200),
        SeatTelemetry(seat_id=2, is_occupied=True, has_cards=True, last_action=OpponentAction.ALL_IN, stack=0, street_bet=8000),
        SeatTelemetry(seat_id=3, is_occupied=True, has_cards=True, last_action=OpponentAction.CALL, stack=3900, street_bet=800),
    ]
    state = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=53_684,
        pot=9_600,
        call_amount=7_200,
        hand=["Qc", "2c"],
        board=["", "", "", "", ""],
        opponents=2,
        hero_position=Position.BB,
        seats=seats,
    )
    assert state.is_ready_for_decision
    assert [s.seat_id for s in state.active_seats] == [2, 3]
    # Max active opponent remaining stack = 3900 (+ 7200 call to match current street) = 11100 < 53684
    assert state.effective_stack == 11_100
    assert state.pot_odds is not None and abs(state.pot_odds - (7200 / 16800)) < 1e-6
    # SPR = (11100 - 7200) / (9600 + 7200) = 3900 / 16800
    assert state.spr is not None and abs(state.spr - (3900 / 16800)) < 1e-6

    v1 = PokerTableState(my_money=980000, pot=40000, call_amount=0, hand=["Ah", "Kd"], board=["", "", "", "", ""], opponents=3)
    upgraded = RichTableState.from_v1_state(v1)
    assert upgraded.is_ready_for_decision
    assert upgraded.street == Street.PREFLOP
    assert upgraded.to_log_dict()["mode"] == "cash_5max"
