"""Tests for Feature 08: Cash 5-Max Strategy v2 Engine (scale invariance, OOP fold discipline, value betting, pot control)."""

from __future__ import annotations

from gop3.games.poker.action_executor import PokerAction
from gop3.games.poker.v2.board_texture import HandRole
from gop3.games.poker.v2.modes import GameMode, get_mode_profile
from gop3.games.poker.v2.state import (
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
)
from gop3.games.poker.v2.strategy_v2 import (
    PokerStrategyEngineV2,
    compute_pot_relative_continue_prob,
)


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


def test_200k_1_j6o_multiway_all_in_folds() -> None:
    """Exact 200k_1.json regression: J6o facing two larger all-ins must cap eligible pot at 4.4M and FOLD."""
    engine = PokerStrategyEngineV2(equity_samples=4_000, seed=42)
    state = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=1_800_000,
        hero_street_bet=200_000,
        pot=13_165_742,
        call_amount=1_800_000,
        hand=["6s", "Jh"],
        board=["", "", "", "", ""],
        opponents=3,
        dealer_seat=4,
        hero_position=Position.BTN,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=1_800_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=0, street_bet=2_803_500, last_action=OpponentAction.ALL_IN),
            SeatTelemetry(seat_id=1, is_occupied=True, has_cards=False, stack=5_803_500, last_action=OpponentAction.FOLD),
            SeatTelemetry(seat_id=2, is_occupied=True, has_cards=True, stack=0, street_bet=9_962_242, last_action=OpponentAction.ALL_IN),
            SeatTelemetry(seat_id=3, is_occupied=True, has_cards=True, stack=1_600_000, street_bet=200_000, last_action=OpponentAction.CALL),
        ],
    )
    assert state.hero_eligible_pot == 4_400_000
    dec = engine.decide(state)
    assert dec.game_action.action == PokerAction.FOLD
    assert dec.ev_check_or_call < 0


def test_calling_station_continue_prob_floor_on_overbets() -> None:
    """Overbet shoves must never collapse opponent continue probability to 0.065."""
    profile = get_mode_profile(GameMode.CASH_5MAX)
    for r in (1.5, 2.5, 5.0, 10.0):
        p_cont = compute_pot_relative_continue_prob(
            raise_extra=r * 100_000.0,
            pot_after_call=100_000.0,
            foldable_opponents=1,
            profile=profile,
            board_wetness=0.25,
            facing_aggression=False,
        )
        assert p_cont >= 0.22, f"Expected calling-station floor >= 0.22 at r={r}, got {p_cont}"


def test_postflop_no_all_in_for_air_weak_draw_and_bluff_catcher() -> None:
    """At SPR <= 2.5, postflop AIR, WEAK_DRAW, and BLUFF_CATCHER must never shove ALL_IN."""
    engine = PokerStrategyEngineV2(equity_samples=3_000, seed=7)

    # AIR: A4o on dry Kc 8d 2s flop (HU, checked to Hero with initiative)
    s_air = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=1_000_000,
        pot=500_000,
        call_amount=0,
        hand=["As", "4h"],
        board=["Kc", "8d", "2s", "", ""],
        opponents=1,
        hero_position=Position.BTN,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=200_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=1_000_000, last_action=OpponentAction.CHECK),
        ],
    )
    dec_air = engine.decide(s_air, hero_has_initiative=True)
    assert dec_air.board_analysis.hero_role == HandRole.AIR
    assert dec_air.game_action.action != PokerAction.ALL_IN
    assert "all_in" not in dec_air.preset_evs

    # WEAK_DRAW: T6o (gutshot to 9? Wait: 8-7-Q-2 -> T6 has gutshot? Better: 9s 7d on Kh 8c 6s? No, 8+6+... T6o on 9c 7h 2d -> gutshot)
    s_weak = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=1_000_000,
        pot=500_000,
        call_amount=0,
        hand=["Ts", "6h"],
        board=["9c", "7h", "2d", "", ""],
        opponents=1,
        hero_position=Position.BTN,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=200_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=1_000_000, last_action=OpponentAction.CHECK),
        ],
    )
    dec_weak = engine.decide(s_weak)
    assert dec_weak.board_analysis.hero_role == HandRole.WEAK_DRAW
    assert dec_weak.game_action.action != PokerAction.ALL_IN
    assert "all_in" not in dec_weak.preset_evs

    # BLUFF_CATCHER: 74o (bottom pair) on Kd Qc 7s 2h turn facing a check
    s_bc = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=1_000_000,
        pot=500_000,
        call_amount=0,
        hand=["7d", "4h"],
        board=["Kc", "Qs", "7s", "2h", ""],
        opponents=1,
        hero_position=Position.BTN,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=200_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=1_000_000, last_action=OpponentAction.CHECK),
        ],
    )
    dec_bc = engine.decide(s_bc)
    assert dec_bc.board_analysis.hero_role == HandRole.BLUFF_CATCHER
    assert dec_bc.game_action.action != PokerAction.ALL_IN
    assert "all_in" not in dec_bc.preset_evs


def test_default_cash_rake_reduces_call_ev_and_folds_marginal_spots() -> None:
    """CASH_5MAX default rake_percent=0.07 lowers passive call EV compared to rake_percent=0.0."""
    # Hero holds Ks Td on Kd 8c 3h 2s river? Wait, let's use a genuine marginal call:
    # Hero holds Qc 9c on Kh 8d 2s river -> check? Better: Hero holds Jh 8h on Qs 8c 4d 2h river facing a 1:1.1 bet
    state = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=1_000_000,
        pot=1_000_000,
        call_amount=500_000,
        hand=["Jh", "8h"],
        board=["Qs", "8c", "4d", "2h", "Tc"],
        opponents=1,
        hero_position=Position.BB,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=500_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=500_000, street_bet=500_000, last_action=OpponentAction.RAISE),
        ],
    )
    dec_no_rake = PokerStrategyEngineV2(equity_samples=4_000, rake_percent=0.0, seed=12).decide(state)
    dec_default_rake = PokerStrategyEngineV2(equity_samples=4_000, seed=12).decide(state)

    # Default engine must apply CASH_5MAX profile rake (7%), lowering call EV by 0.07 * pot_if_call * eq
    expected_rake_drag = 0.07 * (1_000_000 + 500_000) * dec_no_rake.realized_equity
    assert dec_default_rake.ev_check_or_call < dec_no_rake.ev_check_or_call
    assert abs((dec_no_rake.ev_check_or_call - dec_default_rake.ev_check_or_call) - expected_rake_drag) < 1.0


def test_10bb_short_stack_preflop_folds_dominated_and_jams_premiums() -> None:
    """At 10 BB effective stack, short-stack mode folds QJo/97s/trash vs raises, jams AKs/QQ/JJ, and avoids 3.5 BB opens."""
    engine = PokerStrategyEngineV2(equity_samples=4_000, seed=23)

    def _make_10bb_facing_raise(hand: list[str], pos: Position = Position.CO) -> RichTableState:
        return RichTableState(
            mode=GameMode.CASH_5MAX,
            my_money=2_000_000,
            pot=900_000,
            call_amount=600_000,
            hand=hand,
            board=["", "", "", "", ""],
            opponents=1,
            hero_position=pos,
            players_behind=1,
            inferred_bb=200_000,
            min_raise=600_000,
            seats=[
                SeatTelemetry(
                    seat_id=0,
                    is_occupied=True,
                    has_cards=True,
                    stack=1_400_000,
                    street_bet=600_000,
                    last_action=OpponentAction.RAISE,
                ),
            ],
        )

    # Dominated hands & trash fold facing a 3 BB raise at 10 BB effective
    for weak_hand, pos in (
        (["Qh", "Jc"], Position.CO),
        (["9s", "7s"], Position.BTN),
        (["7d", "2c"], Position.SB),
    ):
        dec_w = engine.decide(_make_10bb_facing_raise(weak_hand, pos=pos))
        assert any("short_stack_preflop_mode" in n for n in dec_w.notes)
        assert dec_w.game_action.action == PokerAction.FOLD, f"Expected FOLD for {weak_hand} at 10 BB, got {dec_w.game_action}"

    # Premium hands jam cleanly ALL_IN facing a raise at 10 BB
    for prem_hand in (["As", "Ks"], ["Qh", "Qs"], ["Jh", "Js"]):
        dec_p = engine.decide(_make_10bb_facing_raise(prem_hand, pos=Position.BTN))
        assert any("short_stack_preflop_mode" in n for n in dec_p.notes)
        assert dec_p.game_action.action == PokerAction.ALL_IN, f"Expected ALL_IN for {prem_hand} at 10 BB, got {dec_p.game_action}"

    # Unopened / vs limp at 12.5 BB: no bloated three_quarter_pot or pot opens in short-stack mode
    open_state = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=2_500_000,
        pot=300_000,
        call_amount=200_000,
        hand=["As", "Qs"],
        board=["", "", "", "", ""],
        opponents=2,
        hero_position=Position.BTN,
        players_behind=2,
        inferred_bb=200_000,
        min_raise=200_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=2_300_000, street_bet=200_000, last_action=OpponentAction.CALL),
            SeatTelemetry(seat_id=1, is_occupied=True, has_cards=True, stack=2_400_000, street_bet=100_000, last_action=OpponentAction.NONE),
        ],
    )
    dec_open = engine.decide(open_state)
    assert "three_quarter_pot" not in dec_open.preset_evs
    assert "pot" not in dec_open.preset_evs


def test_postflop_board_connected_ranges_and_wet_value_sizing() -> None:
    """Postflop engine wires board-connected ranges and uses 3/4 pot / pot / all_in on wet value spots."""
    engine = PokerStrategyEngineV2(equity_samples=4_000, seed=31)

    # Set of Queens on wet two-tone connected flop Qc Jh 6h -> strong value must NOT min-bet or half-pot!
    wet_value = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=5_000_000,
        pot=600_000,
        call_amount=0,
        hand=["Qs", "Qd"],
        board=["Qc", "Jh", "6h", "", ""],
        opponents=1,
        hero_position=Position.BTN,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=200_000,
        seats=[
            SeatTelemetry(
                seat_id=0,
                is_occupied=True,
                has_cards=True,
                stack=5_000_000,
                last_action=OpponentAction.CHECK,
            ),
        ],
    )
    dec_val = engine.decide(wet_value)
    assert dec_val.board_analysis.hero_role == HandRole.NUT_VALUE
    assert dec_val.board_analysis.wetness >= 0.40
    assert any("board_flop_check" in d for d in dec_val.opponent_range_descriptions)
    assert "min_raise" not in dec_val.preset_evs
    assert "half_pot" not in dec_val.preset_evs
    assert dec_val.game_action.action in (PokerAction.RAISE, PokerAction.ALL_IN)
    assert dec_val.game_action.raise_preset in ("three_quarter_pot", "pot", "all_in")

    # Facing a turn bet should show `board_turn_raise` in opponent_range_descriptions
    facing_turn = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=3_000_000,
        pot=1_500_000,
        call_amount=600_000,
        hand=["8d", "6d"],
        board=["As", "8c", "4h", "2s", ""],
        opponents=1,
        hero_position=Position.BB,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=600_000,
        seats=[
            SeatTelemetry(
                seat_id=0,
                is_occupied=True,
                has_cards=True,
                stack=2_400_000,
                street_bet=600_000,
                last_action=OpponentAction.RAISE,
            ),
        ],
    )
    dec_turn = engine.decide(facing_turn)
    assert any("board_turn_raise" in d for d in dec_turn.opponent_range_descriptions)


def test_calling_station_continue_prob_tiny_bets_and_pot_sizes() -> None:
    """Tiny bets (r=0.08) must never fabricate 50% fold equity; 0.5-1.0x pot stays GOP3 station-realistic."""
    profile = get_mode_profile(GameMode.CASH_5MAX)
    p_tiny = compute_pot_relative_continue_prob(
        raise_extra=200_000.0, pot_after_call=2_500_000.0, foldable_opponents=1,
        profile=profile, board_wetness=0.275, facing_aggression=False,
    )
    p_half = compute_pot_relative_continue_prob(
        raise_extra=500_000.0, pot_after_call=1_000_000.0, foldable_opponents=1,
        profile=profile, board_wetness=0.35, facing_aggression=False,
    )
    p_3q = compute_pot_relative_continue_prob(
        raise_extra=750_000.0, pot_after_call=1_000_000.0, foldable_opponents=1,
        profile=profile, board_wetness=0.35, facing_aggression=False,
    )
    p_pot = compute_pot_relative_continue_prob(
        raise_extra=1_000_000.0, pot_after_call=1_000_000.0, foldable_opponents=1,
        profile=profile, board_wetness=0.35, facing_aggression=False,
    )

    assert p_tiny >= 0.92, f"Expected tiny-bet continue >= 0.92, got {p_tiny}"
    assert 0.60 <= p_half <= 0.85, f"Expected half-pot continue in [0.60, 0.85], got {p_half}"
    assert 0.50 <= p_3q <= 0.78, f"Expected 3/4-pot continue in [0.50, 0.78], got {p_3q}"
    assert 0.42 <= p_pot <= 0.70, f"Expected pot continue in [0.42, 0.70], got {p_pot}"
    assert p_tiny > p_half > p_3q > p_pot


def test_live_log_regressions_hands_1_3_and_11() -> None:
    """Regressions from live log decisions_205455_cash_5max_3a3751.jsonl."""
    engine = PokerStrategyEngineV2(equity_samples=4_000, seed=42)

    # Hand 1: 76s OESD facing 700k into 5.7M with a bogus OCR street_bet spike (627M >> pot)
    h1_state = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=700_000,
        pot=5_700_000,
        call_amount=700_000,
        hand=["6s", "7s"],
        board=["8s", "9h", "Jc", "", ""],
        opponents=1,
        hero_position=Position.UTG,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=700_000,
        seats=[
            SeatTelemetry(
                seat_id=0, is_occupied=True, has_cards=True,
                stack=0, street_bet=627_000_000, last_action=OpponentAction.ALL_IN,
            ),
        ],
    )
    assert h1_state.hero_eligible_pot == 5_700_000
    dec_h1 = engine.decide(h1_state)
    assert dec_h1.game_action.action == PokerAction.CALL
    assert all("110.00p" not in d for d in dec_h1.opponent_range_descriptions)

    # Hand 3: 97s gutshot (WEAK_DRAW) on paired turn 6d Ts 6s Kd HU -> MUST CHECK, not barrel 3/4 pot
    h3_state = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=1_862_000,
        pot=1_500_000,
        call_amount=0,
        hand=["7h", "9h"],
        board=["6d", "Ts", "6s", "Kd", ""],
        opponents=1,
        hero_position=Position.SB,
        players_behind=1,
        inferred_bb=200_000,
        min_raise=200_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=950_000, last_action=OpponentAction.NONE),
        ],
    )
    dec_h3 = engine.decide(h3_state, hero_has_initiative=True)
    assert dec_h3.board_analysis.hero_role == HandRole.WEAK_DRAW
    assert dec_h3.game_action.action == PokerAction.CHECK

    # Hand 11: KQo (AIR / K-high) on turn 9h 8d 3d 3c, 800k behind into 2.5M pot -> MUST CHECK, not min-bet bluff
    h11_state = RichTableState(
        mode=GameMode.CASH_5MAX,
        my_money=800_000,
        pot=2_500_000,
        call_amount=0,
        hand=["Kc", "Qs"],
        board=["9h", "8d", "3d", "3c", ""],
        opponents=1,
        hero_position=Position.BB,
        players_behind=0,
        inferred_bb=200_000,
        min_raise=200_000,
        seats=[
            SeatTelemetry(seat_id=0, is_occupied=True, has_cards=True, stack=800_000, last_action=OpponentAction.CHECK),
        ],
    )
    dec_h11 = engine.decide(h11_state, hero_has_initiative=True)
    assert dec_h11.board_analysis.hero_role == HandRole.AIR
    assert dec_h11.game_action.action == PokerAction.CHECK
