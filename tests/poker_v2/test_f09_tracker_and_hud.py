"""Tests for Feature 09: Multi-frame HandTracker & persistent Bayesian OpponentHUDStore."""

from __future__ import annotations

from pathlib import Path

from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.state import (
    HERO_SEAT_ID,
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
    Street,
)
from gop3.games.poker.v2.tracker import HandTracker, OpponentHUDStore


def test_hand_tracker_lifecycle_bb_carry_forward_and_initiative(tmp_path: Path) -> None:
    db_file = tmp_path / "opponents_db.json"
    hud = OpponentHUDStore(db_path=db_file)
    tracker = HandTracker(hud=hud)

    # Hand 1 Preflop: BB inferred as 1,000, Hero raises on BTN -> gains initiative
    s_pre = RichTableState(
        my_money=100_000,
        pot=2_500,
        call_amount=1_000,
        hand=["As", "Ks"],
        board=["", "", "", "", ""],
        opponents=2,
        dealer_seat=HERO_SEAT_ID,
        hero_position=Position.BTN,
        inferred_bb=1_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, name="StationBob", stack=90_000, last_action=OpponentAction.CALL),
            SeatTelemetry(seat_id=1, is_occupied=True, has_cards=True, name="NitAlice", stack=85_000, last_action=OpponentAction.NONE),
        ],
    )
    tracker.update_on_turn(s_pre)
    assert tracker.hand_id == 1
    assert tracker.hand_big_blind == 1_000
    tracker.record_hero_action(s_pre, GameAction(PokerAction.RAISE, amount=3_000, raise_to=4_000, raise_preset="pot"))
    assert tracker.hero_has_initiative is True
    assert tracker.preflop_aggressor_seat == HERO_SEAT_ID

    # Still Hand 1 Preflop (re-action or post-raise check) -> NitAlice folded to Hero's raise, StationBob called!
    s_pre_after = RichTableState(
        my_money=96_000,
        pot=9_000,
        call_amount=0,
        hand=["As", "Ks"],
        board=["", "", "", "", ""],
        opponents=1,
        dealer_seat=HERO_SEAT_ID,
        hero_position=Position.BTN,
        inferred_bb=1_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, name="StationBob", stack=87_000, last_action=OpponentAction.CALL),
            SeatTelemetry(seat_id=1, is_occupied=True, has_cards=False, name="NitAlice", stack=85_000, last_action=OpponentAction.FOLD),
        ],
    )
    tracker.update_on_turn(s_pre_after)
    assert tracker.hand_id == 1  # Same hand!

    # Hand 1 Flop: postflop heuristic guessed inferred_bb=3,000, tracker MUST restore exact preflop BB=1,000!
    s_flop = RichTableState(
        my_money=96_000,
        pot=18_000,
        call_amount=0,
        hand=["As", "Ks"],
        board=["Ad", "7c", "2s", "", ""],
        opponents=1,
        dealer_seat=HERO_SEAT_ID,
        hero_position=Position.BTN,
        inferred_bb=3_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, name="StationBob", stack=87_000, last_action=OpponentAction.CHECK),
        ],
    )
    hints = tracker.update_on_turn(s_flop)
    assert tracker.hand_id == 1
    assert tracker.current_street == Street.FLOP
    assert s_flop.inferred_bb == 1_000
    assert tracker.hero_has_initiative is True
    assert 0 in hints

    # Hand 2 Preflop: new hole cards dealt -> increments hand_id to 2 and persists HUD JSON to disk!
    s_hand2 = RichTableState(
        my_money=108_000,
        pot=1_500,
        call_amount=1_000,
        hand=["7c", "2d"],
        board=["", "", "", "", ""],
        opponents=2,
        dealer_seat=3,
        hero_position=Position.CO,
        inferred_bb=1_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, name="StationBob", stack=78_000, last_action=OpponentAction.CALL),
            SeatTelemetry(seat_id=1, is_occupied=True, has_cards=False, name="NitAlice", stack=84_000, last_action=OpponentAction.FOLD),
        ],
    )
    tracker.update_on_turn(s_hand2)
    assert tracker.hand_id == 2
    assert tracker.hero_has_initiative is False
    assert db_file.is_file()

    # Reload HUD from disk and verify StationBob has higher VPIP and lower Fold-to-Bet than NitAlice
    reloaded = OpponentHUDStore(db_path=db_file)
    bob = reloaded.profiles["stationbob"]
    alice = reloaded.profiles["nitalice"]
    assert bob.hands_seen == 2 and bob.vpip_hands == 2
    assert alice.hands_seen == 2 and alice.vpip_hands == 0
    assert bob.smoothed_vpip() > alice.smoothed_vpip()
    assert alice.smoothed_fold_to_bet() > bob.smoothed_fold_to_bet()


def test_infer_big_blind_position_and_action_aware() -> None:
    from gop3.games.poker.v2.telemetry import infer_big_blind_and_min_raise

    # Hand #1 scenario: Hero is BB with 800, opponents min-raised to 1600 -> BB must be 800 (not 1600)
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

    # Unknown position, seat with 1600 has RAISE badge -> BB must be 800 (not 1600)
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

    # Genuine SB=400, BB=800 -> BB must be 800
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

    # Hand #1 erroneously inferred BB=1600 preflop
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

    # Hand #2 observes true BB=800 preflop -> Cash 5-Max lowers table_bb to 800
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

    # Hand #2 Flop carries confirmed 800 forward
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

    # Switching tables clears table_bb and hand_big_blind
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
