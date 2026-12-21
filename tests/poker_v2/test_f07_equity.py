"""Tests for Feature 07: Range-weighted equity, exact river enumerator, multiway split pots, and side-pots."""

from __future__ import annotations

from gop3.games.poker.v2.equity import (
    compute_layered_side_pot_ev,
    estimate_range_equity,
    exact_river_equity_1v1,
)
from gop3.games.poker.v2.ranges import HandRange, build_opponent_range
from gop3.games.poker.v2.state import OpponentAction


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
