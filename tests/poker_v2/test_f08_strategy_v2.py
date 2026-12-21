"""Tests for Feature 08: Cash 5-Max Strategy v2 Engine (scale invariance, OOP fold discipline, value betting, pot control)."""

from __future__ import annotations

from gop3.games.poker.action_executor import PokerAction
from gop3.games.poker.v2.modes import GameMode
from gop3.games.poker.v2.state import (
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
)
from gop3.games.poker.v2.strategy_v2 import PokerStrategyEngineV2


def test_pot_scale_invariance_2k_vs_2M_pot() -> None:
    """Multiplying all chip stacks/pot/bets by 1,000x must yield the exact same action & preset (fixes Bug 1 & Bug 2!)."""
    engine = PokerStrategyEngineV2(equity_samples=4_000, seed=42)

    low_stakes = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=100_000,
        pot=2_500,
        call_amount=500,
        hand=["As", "Ks"],
        board=["Qs", "Js", "4d", "", ""],
        opponents=1,
        hero_position=Position.BTN,
        players_behind=0,
        inferred_bb=200,
        min_raise=500,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=95_000, street_bet=500, last_action=OpponentAction.RAISE)
        ],
    )
    high_stakes = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=100_000_000,
        pot=2_500_000,
        call_amount=500_000,
        hand=["As", "Ks"],
        board=["Qs", "Js", "4d", "", ""],
        opponents=1,
        hero_position=Position.BTN,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=500_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=95_000_000, street_bet=500_000, last_action=OpponentAction.RAISE)
        ],
    )

    d_low = engine.decide(low_stakes)
    d_high = engine.decide(high_stakes)

    assert d_low.game_action.action == d_high.game_action.action
    assert d_low.game_action.raise_preset == d_high.game_action.raise_preset
    assert abs((d_high.best_ev / 1000.0) - d_low.best_ev) < 1e-3


def test_preflop_discipline_folds_trash_facing_raises_on_real_fixture_scenarios() -> None:
    """Verify Strategy v2 folds dominated OOP trash (2s Qc vs 62.5k raise; Qc 2c vs 10BB shove) where v1 spewed."""
    engine = PokerStrategyEngineV2(equity_samples=4_000, seed=11)

    # Scenario A: 1177942_125k_62500.png — Hero holds 2s Qc in BB facing 62,500 raise (75,000 total, BB=12,500) + 3 active opps
    s_1177 = RichTableState(
        my_money=1_177_942,
        pot=125_000,
        call_amount=62_500,
        hand=["2s", "Qc"],
        board=["", "", "", "", ""],
        opponents=4,
        hero_position=Position.BB,
        players_behind=3,
        inferred_bb=12_500,
        min_raise=62_500,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=556_250, street_bet=12_500, last_action=OpponentAction.CALL),
            SeatTelemetry(seat_id=1, is_occupied=True, has_cards=True, stack=277_671, street_bet=12_500, last_action=OpponentAction.CALL),
            SeatTelemetry(seat_id=2, is_occupied=True, has_cards=True, stack=550_000, street_bet=75_000, last_action=OpponentAction.RAISE),
            SeatTelemetry(seat_id=3, is_occupied=True, has_cards=True, stack=612_500, street_bet=12_500, last_action=OpponentAction.CALL),
        ],
    )
    dec_a = engine.decide(s_1177)
    assert dec_a.game_action.action == PokerAction.FOLD

    # Scenario B: 53684_9600_7200.png — Hero holds Qc 2c facing 7,200 ALL-IN (8,000 total = 10x BB) + short-stack caller behind
    s_53684 = RichTableState(
        my_money=53_684,
        pot=9_600,
        call_amount=7_200,
        hand=["Qc", "2c"],
        board=["", "", "", "", ""],
        opponents=2,
        hero_position=Position.SB,
        players_behind=1,
        inferred_bb=800,
        min_raise=7_200,
        seats=[
            SeatTelemetry(seat_id=2, is_occupied=True, has_cards=True, stack=0, street_bet=8_000, last_action=OpponentAction.ALL_IN),
            SeatTelemetry(seat_id=3, is_occupied=True, has_cards=True, stack=3_900, street_bet=800, last_action=OpponentAction.CALL),
        ],
    )
    dec_b = engine.decide(s_53684)
    assert dec_b.game_action.action == PokerAction.FOLD


def test_value_betting_pocket_aces_and_pot_control_with_ace_high_on_paired_turn() -> None:
    engine = PokerStrategyEngineV2(equity_samples=4_000, seed=99)

    # Scenario C: 2450000_250000_0.png — Hero holds Ah As overpair on 7c Js Kh flop, checked to Hero -> MUST VALUE BET!
    s_aa = RichTableState(
        my_money=2_450_000,
        pot=250_000,
        call_amount=0,
        hand=["Ah", "As"],
        board=["7c", "Js", "Kh", "", ""],
        opponents=3,
        hero_position=Position.BB,
        players_behind=2,
        inferred_bb=40_000,
        min_raise=40_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=1_950_000, last_action=OpponentAction.NONE),
            SeatTelemetry(seat_id=1, is_occupied=True, has_cards=True, stack=2_450_000, last_action=OpponentAction.NONE),
            SeatTelemetry(seat_id=2, is_occupied=True, has_cards=True, stack=1_905_942, last_action=OpponentAction.CHECK),
        ],
    )
    dec_aa = engine.decide(s_aa)
    assert dec_aa.game_action.action in (PokerAction.RAISE, PokerAction.ALL_IN)
    assert dec_aa.game_action.amount >= 40_000

    # Scenario D: 3051478_400000_0.png — Hero holds As Th (only Ace-high!) on 8c 6h 3s 3d turn vs 2 opponents, call=0
    # Conditional equity when called is terrible -> MUST CHECK for pot control instead of spew-bluffing multiway!
    s_turn_ace_high = RichTableState(
        my_money=3_051_478,
        pot=400_000,
        call_amount=0,
        hand=["As", "Th"],
        board=["8c", "6h", "3s", "3d", ""],
        opponents=2,
        hero_position=Position.BB,
        players_behind=1,
        inferred_bb=50_000,
        min_raise=50_000,
        seats=[
            SeatTelemetry(seat_id=2, is_occupied=True, has_cards=True, stack=1_439_192, last_action=OpponentAction.CHECK),
            SeatTelemetry(seat_id=3, is_occupied=True, has_cards=True, stack=400_000, last_action=OpponentAction.NONE),
        ],
    )
    dec_turn = engine.decide(s_turn_ace_high)
    assert dec_turn.game_action.action == PokerAction.CHECK
