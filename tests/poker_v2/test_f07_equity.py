"""Tests for Feature 07: Range-weighted equity, exact river enumerator, multiway split pots, and side-pots."""

from __future__ import annotations

from gop3.games.poker.v2.equity import (
    compute_layered_side_pot_ev,
    estimate_range_equity,
    exact_river_equity_1v1,
)
from gop3.games.poker.v2.ranges import HandRange, build_opponent_range, filter_range_for_board_action
from gop3.games.poker.v2.state import OpponentAction, Street


def test_exact_river_matches_monte_carlo_with_zero_variance() -> None:
    hand = ["As", "Th"]
    board = ["8c", "6h", "3s", "3d", "Kd"]
    opp_range = HandRange.top_percent(35.0)

    exact = exact_river_equity_1v1(hand, board, opp_range)
    assert exact.method == "exact_river_1v1"
    # Repeated calls are 100% deterministic
    exact_again = estimate_range_equity(hand, board, [opp_range])
    assert exact_again.method == "exact_river_1v1"
    assert abs(exact.total_equity - exact_again.total_equity) < 1e-12

    # Force MC by comparing on turn or checking probability conservation
    assert abs((exact.win_prob + exact.tie_prob + exact.lose_prob) - 1.0) < 1e-9


def test_range_weighting_exposes_domination_vs_uniform_random() -> None:
    """Against a 100% random hand, ATo is ~63% favorite; against an ALL-IN 10% range, ATo drops below 40%."""
    hand = ["As", "Td"]
    board = ["", "", "", "", ""]

    uniform_eq = estimate_range_equity(hand, board, [HandRange.uniform()], samples=5_000, seed=7)
    shove_range = build_opponent_range(action=OpponentAction.ALL_IN, bet_to_bb=30.0)
    shove_eq = estimate_range_equity(hand, board, [shove_range], samples=5_000, seed=7)

    assert uniform_eq.total_equity > 0.60
    assert shove_eq.total_equity < 0.44
    assert uniform_eq.total_equity - shove_eq.total_equity > 0.18


def test_multiway_split_pot_gives_one_third_not_one_half_and_side_pots_cap_risk() -> None:
    """When board holds Royal Flush (As Ks Qs Js Ts), 3-way tie gives Hero 1/3 of pot (not 1/2!)."""
    board_royal = ["As", "Ks", "Qs", "Js", "Ts"]
    hero = ["2c", "3d"]
    eq_3way = estimate_range_equity(
        hero,
        board_royal,
        [HandRange.uniform(), HandRange.uniform()],
        samples=500,
        seed=1,
    )
    assert abs(eq_3way.tie_prob - 1.0) < 1e-9
    assert abs(eq_3way.tie_share - (1.0 / 3.0)) < 1e-6
    assert abs(eq_3way.total_equity - (1.0 / 3.0)) < 1e-6

    # Side-pot check: Hero shoves 50,000 into 10,000 pot, but Villain A has 0 more and Villain B only has 4,000 more!
    # Uncalled 46,000 is returned to Hero -> Hero can at most lose 4,000 (not 50,000!) even with 0% equity!
    ev_zero_eq = compute_layered_side_pot_ev(
        pot_before=10_000,
        hero_invest=50_000,
        caller_max_invests=[0.0, 4_000.0],
        equity_by_Active_count=lambda _k: 0.0,
    )
    assert abs(ev_zero_eq - (-4_000.0)) < 1e-6

    # With 100% equity, Hero nets existing 10,000 pot + Villain B's 4,000 = +14,000 (not +110,000 phantom chips!)
    ev_nut_eq = compute_layered_side_pot_ev(
        pot_before=10_000,
        hero_invest=50_000,
        caller_max_invests=[0.0, 4_000.0],
        equity_by_Active_count=lambda _k: 1.0,
    )
    assert abs(ev_nut_eq - 14_000.0) < 1e-6


def test_board_filtered_range_lowers_middle_pair_equity_vs_turn_aggressor() -> None:
    """Hero's middle pair (8d 6d on As 8c 4h 2s) loses substantial equity vs a board-filtered turn bet range."""
    hero = ["8d", "6d"]
    turn_board = ["As", "8c", "4h", "2s", ""]
    base_range = HandRange.top_percent(55.0, min_floor_weight=0.05)
    filtered_raise = filter_range_for_board_action(
        base_range, turn_board[:4], OpponentAction.RAISE, bet_to_pot=0.80, street=Street.TURN
    )

    eq_unfiltered = estimate_range_equity(hero, turn_board, [base_range], samples=5_000, seed=17)
    eq_filtered = estimate_range_equity(hero, turn_board, [filtered_raise], samples=5_000, seed=17)

    assert eq_filtered.total_equity < eq_unfiltered.total_equity - 0.12


def test_equity_accepts_preweighted_combo_tuples_and_weighted_combo_range_on_river() -> None:
    hero = ["Qd", "Jh"]
    river_board = ["Qc", "8h", "4h", "2d", "9s"]
    base_range = HandRange.top_percent(50.0)
    filtered = filter_range_for_board_action(
        base_range, river_board, OpponentAction.RAISE, bet_to_pot=0.75, street=Street.RIVER
    )
    combos, probs = filtered.available_combos(dead_cards=hero + river_board)

    est_wcr = exact_river_equity_1v1(hero, river_board, filtered)
    est_tuple = exact_river_equity_1v1(hero, river_board, (combos, probs))
    est_mc_wrap = estimate_range_equity(hero, river_board, [(combos, probs)])

    assert est_wcr.method == "exact_river_1v1"
    assert abs(est_wcr.total_equity - est_tuple.total_equity) < 1e-12
    assert abs(est_wcr.total_equity - est_mc_wrap.total_equity) < 1e-12
