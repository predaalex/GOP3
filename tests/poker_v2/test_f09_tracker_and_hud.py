"""Tests for HandTracker: true total_wealth PnL, auto top-up loss tracking, rake estimate, and stop-loss."""

from __future__ import annotations

import json
from pathlib import Path

from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.logging_utils import PokerV2Logger
from gop3.games.poker.v2.state import (
    HERO_SEAT_ID,
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
    Street,
)
from gop3.games.poker.v2.tracker import HandTracker


def test_hand_tracker_lifecycle_bb_carry_forward_and_wealth_pnl(tmp_path: Path) -> None:
    logger = PokerV2Logger(log_dir=tmp_path, console=False, session_tag="tracker_test")
    tracker = HandTracker(logger=logger)

    try:
        # Hand 1 Preflop: bank=50M, stack=2M, hero_bet=0 => total_wealth=52,000,000
        s_pre = RichTableState(
            bank_balance=50_000_000,
            my_money=2_000_000,
            pot=500_000,
            call_amount=200_000,
            hand=["As", "Ks"],
            board=["", "", "", "", ""],
            opponents=2,
            dealer_seat=HERO_SEAT_ID,
            hero_position=Position.BTN,
            inferred_bb=200_000,
            seats=[
                SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=1_900_000, last_action=OpponentAction.CALL),
                SeatTelemetry(seat_id=1, is_occupied=True, has_cards=True, stack=1_800_000, last_action=OpponentAction.NONE),
            ],
        )
        tracker.update_on_turn(s_pre)
        assert tracker.hand_id == 1
        assert tracker.hand_big_blind == 200_000
        assert tracker.session_start_wealth == 52_000_000
        tracker.record_hero_action(
            s_pre,
            GameAction(PokerAction.RAISE, amount=600_000, raise_to=800_000, raise_preset="pot"),
        )
        assert tracker.hero_has_initiative is True
        assert tracker.preflop_aggressor_seat == HERO_SEAT_ID

        # Hand 1 Flop: postflop heuristic guessed BB=600k, tracker restores exact preflop BB=200k
        s_flop = RichTableState(
            bank_balance=50_000_000,
            my_money=1_400_000,
            pot=1_700_000,
            call_amount=0,
            hand=["As", "Ks"],
            board=["Ad", "7c", "2s", "", ""],
            opponents=1,
            dealer_seat=HERO_SEAT_ID,
            hero_position=Position.BTN,
            inferred_bb=600_000,
            seats=[
                SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=1_400_000, last_action=OpponentAction.CHECK),
            ],
        )
        tracker.update_on_turn(s_flop)
        assert tracker.hand_id == 1
        assert tracker.current_street == Street.FLOP
        assert s_flop.inferred_bb == 200_000
        assert tracker.hero_has_initiative is True

        # Hand 2 Preflop: Hero WON Hand 1 (1.7M pot, ~7% rake = 119k => net +981k -> wealth 52,981,000)
        s_hand2 = RichTableState(
            bank_balance=50_000_000,
            my_money=2_981_000,
            pot=300_000,
            call_amount=200_000,
            hand=["7c", "2d"],
            board=["", "", "", "", ""],
            opponents=2,
            dealer_seat=3,
            hero_position=Position.CO,
            inferred_bb=200_000,
            seats=[
                SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=1_500_000, last_action=OpponentAction.CALL),
                SeatTelemetry(seat_id=1, is_occupied=True, has_cards=False, stack=1_800_000, last_action=OpponentAction.FOLD),
            ],
        )
        tracker.update_on_turn(s_hand2)
        assert tracker.hand_id == 2
        assert tracker.hero_has_initiative is False
        assert tracker.last_hand_pnl == 981_000
        assert tracker.cumulative_pnl == 981_000
        assert tracker.completed_hands == 1
        assert tracker.session_bb_per_100 is not None
        assert abs(tracker.session_bb_per_100 - 490.5) < 0.1

        # Hand 3 Preflop: Hero busted Hand 2 and AUTO TOPPED UP!
        # Table stack still reads 2,000,000, but bankroll dropped by 2,981,000 -> total_wealth dropped by 2,981,000!
        s_hand3 = RichTableState(
            bank_balance=47_019_000,
            my_money=2_000_000,
            pot=300_000,
            call_amount=200_000,
            hand=["Qh", "Jh"],
            board=["", "", "", "", ""],
            opponents=2,
            dealer_seat=0,
            hero_position=Position.UTG,
            inferred_bb=200_000,
        )
        tracker.update_on_turn(s_hand3)
        assert tracker.hand_id == 3
        assert tracker.last_hand_pnl == -3_962_000
        assert tracker.cumulative_pnl == -2_981_000
        assert tracker.completed_hands == 2

        events = [
            json.loads(line)
            for line in logger.jsonl_file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        hr_events = [e for e in events if e["event"] == "hand_result"]
        assert len(hr_events) == 2
        assert hr_events[0]["hand_pnl"] == 981_000
        assert hr_events[0]["est_rake"] == 119_000
        assert hr_events[0]["est_rake_pct"] == 0.07
        assert hr_events[1]["hand_pnl"] == -3_962_000
        assert hr_events[1]["cumulative_pnl"] == -2_981_000
    finally:
        logger.close()


def test_hand_tracker_stop_loss_and_table_switch_preserves_pnl() -> None:
    tracker = HandTracker(fixed_bb=200_000)

    h1 = RichTableState(
        bank_balance=50_000_000,
        my_money=2_000_000,
        pot=300_000,
        call_amount=200_000,
        hand=["As", "Ah"],
        board=["", "", "", "", ""],
        inferred_bb=200_000,
    )
    tracker.update_on_turn(h1)

    # Lose 30M across a table switch (15 BI at 2M buy-in)
    tracker.reset_table_context()
    assert tracker.fixed_bb == 200_000
    assert tracker.table_bb is None

    h2 = RichTableState(
        bank_balance=20_000_000,
        my_money=2_000_000,
        pot=300_000,
        call_amount=200_000,
        hand=["Kd", "Qs"],
        board=["", "", "", "", ""],
        inferred_bb=200_000,
    )
    tracker.update_on_turn(h2)
    assert tracker.cumulative_pnl == -30_000_000

    # Stop-loss disabled when 0
    hit_off, _ = tracker.should_stop_loss(stop_loss_bi=0.0, buyin=2_000_000)
    assert hit_off is False

    # Not triggered at 20 BI limit
    hit_20, _ = tracker.should_stop_loss(stop_loss_bi=20.0, buyin=2_000_000)
    assert hit_20 is False

    # Triggered at 15 BI limit
    hit_15, reason = tracker.should_stop_loss(stop_loss_bi=15.0, buyin=2_000_000)
    assert hit_15 is True
    assert "-30,000,000" in reason


def test_infer_big_blind_position_and_action_aware() -> None:
    from gop3.games.poker.v2.telemetry import infer_big_blind_and_min_raise

    bb1, _ = infer_big_blind_and_min_raise(
        street=Street.PREFLOP,
        pot=4_000,
        call_amount=800,
        my_money=39_200,
        hero_street_bet=800,
        seat_bets=[1_600, 1_600],
        hero_position=Position.BB,
        seat_actions=[OpponentAction.RAISE, OpponentAction.CALL],
    )
    assert bb1 == 800

    bb2, _ = infer_big_blind_and_min_raise(
        street=Street.PREFLOP,
        pot=4_000,
        call_amount=800,
        my_money=39_200,
        hero_street_bet=None,
        seat_bets=[800, 1_600],
        hero_position=Position.UNKNOWN,
        seat_actions=[OpponentAction.CALL, OpponentAction.RAISE],
    )
    assert bb2 == 800

    bb3, _ = infer_big_blind_and_min_raise(
        street=Street.PREFLOP,
        pot=2_000,
        call_amount=400,
        my_money=42_416,
        hero_street_bet=400,
        seat_bets=[800, 800],
        hero_position=Position.SB,
        seat_actions=[OpponentAction.CALL, OpponentAction.NONE],
    )
    assert bb3 == 800


def test_hand_tracker_table_bb_refines_downward_and_resets() -> None:
    tracker = HandTracker()

    h1 = RichTableState(
        my_money=39_200,
        pot=4_000,
        call_amount=800,
        hand=["3c", "Th"],
        board=["", "", "", "", ""],
        inferred_bb=1_600,
    )
    tracker.update_on_turn(h1)
    assert tracker.table_bb == 1_600
    assert tracker.hand_big_blind == 1_600

    h2_pre = RichTableState(
        my_money=42_416,
        pot=2_000,
        call_amount=400,
        hand=["3s", "Qs"],
        board=["", "", "", "", ""],
        inferred_bb=800,
    )
    tracker.update_on_turn(h2_pre)
    assert tracker.table_bb == 800
    assert tracker.hand_big_blind == 800
    assert h2_pre.inferred_bb == 800

    h2_flop = RichTableState(
        my_money=41_616,
        pot=5_600,
        call_amount=0,
        hand=["3s", "Qs"],
        board=["4h", "Ac", "7d", "", ""],
        inferred_bb=900,
    )
    tracker.update_on_turn(h2_flop)
    assert h2_flop.inferred_bb == 800

    tracker.reset_table_context()
    assert tracker.table_bb is None
    assert tracker.hand_big_blind is None


def test_fixed_bb_overrides_inference_on_all_streets() -> None:
    from gop3.games.poker.v2.telemetry import infer_big_blind_and_min_raise

    bb_pre, _ = infer_big_blind_and_min_raise(
        street=Street.PREFLOP,
        pot=4_000,
        call_amount=800,
        my_money=39_200,
        hero_street_bet=800,
        seat_bets=[1_600, 1_600],
        fixed_bb=800,
    )
    assert bb_pre == 800

    tracker = HandTracker(fixed_bb=800)
    h1 = RichTableState(
        my_money=39_200,
        pot=4_000,
        call_amount=800,
        hand=["3c", "Th"],
        board=["", "", "", "", ""],
        inferred_bb=1_600,
    )
    tracker.update_on_turn(h1)
    assert tracker.table_bb == 800
    assert tracker.hand_big_blind == 800
    assert h1.inferred_bb == 800

    h1_flop = RichTableState(
        my_money=38_400,
        pot=12_000,
        call_amount=0,
        hand=["3c", "Th"],
        board=["Ac", "Jc", "9c", "", ""],
        inferred_bb=2_000,
    )
    tracker.update_on_turn(h1_flop)
    assert h1_flop.inferred_bb == 800

    tracker.reset_table_context()
    assert tracker.fixed_bb == 800
    assert tracker.table_bb is None
