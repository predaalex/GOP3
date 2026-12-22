"""Tests for Feature 06: 169-hand preflop ranges & board texture/draw analyzer."""

from __future__ import annotations

from gop3.games.poker.v2.board_texture import HandRole, analyze_board_and_hand
from gop3.games.poker.v2.modes import GameMode, get_mode_profile
from gop3.games.poker.v2.ranges import (
    SHORT_STACK_CALL_SHOVE_TOP_PCT,
    SHORT_STACK_HAND_ORDER_169,
    SHORT_STACK_OPEN_TOP_PCT,
    SHORT_STACK_PUSH_TOP_PCT,
    HandRange,
    build_opponent_range,
    canonicalize_starting_hand,
    filter_range_for_board_action,
    is_short_stack_mode,
    short_stack_top_pct,
    starting_hand_top_pct,
)
from gop3.games.poker.v2.state import OpponentAction, Position, Street


def test_169_canonicalization_ordering_and_range_slicing() -> None:
    assert canonicalize_starting_hand("2s", "Qc") == "Q2o"
    assert canonicalize_starting_hand("Qc", "2c") == "Q2s"
    assert canonicalize_starting_hand("Ah", "As") == "AA"

    assert starting_hand_top_pct("Ah", "As") < 1.0
    assert starting_hand_top_pct("As", "Ks") < starting_hand_top_pct("As", "Kd")
    assert starting_hand_top_pct("Qc", "2c") < starting_hand_top_pct("2s", "Qc")
    assert starting_hand_top_pct("7s", "2d") > 95.0

    # Top 15% open-raise range sliced to 30% calling fraction -> tight ~4.5% strong continuing range!
    open_range = build_opponent_range(action=OpponentAction.RAISE, bet_to_bb=3.0)
    assert open_range.weights.get("AA", 0.0) == 1.0
    assert open_range.weights.get("72o", 0.0) <= 0.05

    called_slice = open_range.slice_top_fraction(0.25)
    assert called_slice.weights.get("AA", 0.0) == 1.0
    assert called_slice.weights.get("K9s", 0.0) == 0.0

    # Dead-card filtering removes impossible combos
    combos, probs = called_slice.available_combos(dead_cards=["As", "Ah", "Kh"])
    assert len(combos) == len(probs)
    assert abs(float(probs.sum()) - 1.0) < 1e-9
    assert all("As" not in pair and "Ah" not in pair for pair in combos)

    # Royal poker mode only generates combos from T..A
    royal_prof = get_mode_profile(GameMode.ROYAL_POKER)
    r_range = HandRange.top_percent(30.0, profile=royal_prof)
    r_combos, _ = r_range.available_combos(dead_cards=["As"], profile=royal_prof)
    assert all(c1[0] in "TJQKA" and c2[0] in "TJQKA" for c1, c2 in r_combos)


def test_board_texture_draws_overpairs_and_board_pair_detection() -> None:
    # 1) Dry rainbow flop with pocket Aces (mirroring 2450000_250000_0.png: Ah As on 7c Js Kh)
    aa_flop = analyze_board_and_hand(["Ah", "As"], ["7c", "Js", "Kh", "", ""])
    assert aa_flop.is_rainbow is True
    assert aa_flop.hero_has_overpair is True
    assert aa_flop.hero_role == HandRole.STRONG_VALUE

    # 2) Combo draw: As Ks on Qs Js 4d (Nut flush draw + OESD/broadway straight outs = 12+ outs!)
    combo = analyze_board_and_hand(["As", "Ks"], ["Qs", "Js", "4d", "", ""])
    assert combo.is_two_tone is True
    assert combo.hero_nut_flush_draw is True
    assert combo.hero_gutshot is True
    assert combo.hero_clean_outs == 12  # 9 remaining spades + 3 non-spade Tens
    assert combo.hero_role == HandRole.COMBO_DRAW
    assert combo.wetness > aa_flop.wetness

    # 3) Paired board where Hero only holds Ace-high (mirroring 3051478_400000_0.png: As Th on 8c 6h 3s 3d)
    # Must NOT misclassify board's pair of 3s as Hero having a strong made pair!
    board_pair = analyze_board_and_hand(["As", "Th"], ["8c", "6h", "3s", "3d", ""])
    assert board_pair.is_paired is True
    assert board_pair.hero_made_category == "PAIR"
    assert board_pair.hero_has_top_pair is False
    assert board_pair.hero_role == HandRole.BLUFF_CATCHER


def test_short_stack_10_to_15bb_charts_prioritize_domination_over_low_connectors() -> None:
    assert len(SHORT_STACK_HAND_ORDER_169) == 169
    assert is_short_stack_mode(10.0) is True
    assert is_short_stack_mode(15.0) is True
    assert is_short_stack_mode(15.1) is False
    assert is_short_stack_mode(None) is False

    # High-card domination & pairs outrank low suited connectors at 10-15 BB
    assert short_stack_top_pct("Ah", "9c") < short_stack_top_pct("9s", "7s")
    assert short_stack_top_pct("6h", "6c") < short_stack_top_pct("7s", "6s")
    assert short_stack_top_pct("Kh", "Jc") < short_stack_top_pct("6s", "5s")
    assert short_stack_top_pct("Qh", "Jc") < short_stack_top_pct("5s", "4s")

    # Dominated hands (QJo, 97s) sit outside tight open & call-vs-shove ranges
    assert short_stack_top_pct("9s", "7s") > SHORT_STACK_PUSH_TOP_PCT[Position.BTN]
    assert short_stack_top_pct("9s", "7s") > SHORT_STACK_OPEN_TOP_PCT[Position.BTN]
    assert short_stack_top_pct("Qh", "Jc") > SHORT_STACK_OPEN_TOP_PCT[Position.BTN]
    assert short_stack_top_pct("Qh", "Jc") > SHORT_STACK_CALL_SHOVE_TOP_PCT[Position.BB]

    # Premiums sit well inside every position's open/push/call-shove chart
    for pos in (Position.UTG, Position.CO, Position.BTN, Position.SB, Position.BB):
        assert short_stack_top_pct("As", "Ks") < SHORT_STACK_CALL_SHOVE_TOP_PCT[pos]
        assert short_stack_top_pct("Qs", "Qc") < SHORT_STACK_CALL_SHOVE_TOP_PCT[pos]
        assert short_stack_top_pct("Js", "Jc") < SHORT_STACK_CALL_SHOVE_TOP_PCT[pos]


def test_filter_range_for_board_action_reweights_pairs_draws_and_caps_checks() -> None:
    base = HandRange.top_percent(60.0, min_floor_weight=0.10)
    turn_board = ["Qc", "8h", "4h", "2d"]

    r_raise = filter_range_for_board_action(
        base, turn_board, OpponentAction.RAISE, bet_to_pot=0.85, street=Street.TURN
    )
    r_call = filter_range_for_board_action(
        base, turn_board, OpponentAction.CALL, bet_to_pot=0.75, street=Street.TURN
    )
    r_check = filter_range_for_board_action(
        base, turn_board, OpponentAction.CHECK, bet_to_pot=0.0, street=Street.TURN
    )

    raise_probs = r_raise.combo_prob_map()
    call_probs = r_call.combo_prob_map()
    check_probs = r_check.combo_prob_map()

    def _prob(pmap, c1, c2):
        return pmap.get((c1, c2), pmap.get((c2, c1), 0.0))

    assert abs(sum(raise_probs.values()) - 1.0) < 1e-9
    assert abs(sum(call_probs.values()) - 1.0) < 1e-9
    assert abs(sum(check_probs.values()) - 1.0) < 1e-9

    # Missed K3o gets heavily discounted vs board pair (QT), set (88), and flush draw (Ah Jh) on turn bet
    p_k3_raise = _prob(raise_probs, "Kd", "3s")
    p_qt_raise = _prob(raise_probs, "Qs", "Ts")
    p_set_raise = _prob(raise_probs, "8s", "8d")
    p_fd_raise = _prob(raise_probs, "Ah", "Jh")

    assert p_set_raise > p_qt_raise > p_k3_raise * 5.0
    assert p_fd_raise > p_k3_raise * 4.0

    # CALL keeps pairs and flush draws strongly weighted over pure air (K3o)
    assert _prob(call_probs, "Qs", "Ts") > _prob(call_probs, "Kd", "3s") * 4.0
    assert _prob(call_probs, "Ah", "Jh") > _prob(call_probs, "Kd", "3s") * 3.5

    # CHECK caps sets/monsters well below RAISE while keeping missed air relatively higher
    assert _prob(check_probs, "8s", "8d") < _prob(raise_probs, "8s", "8d") * 0.65
    assert _prob(check_probs, "Kd", "3s") > _prob(raise_probs, "Kd", "3s") * 3.0

    # Postflop slice_top_fraction keeps strongest board-connected combos (sets/top pairs) over missed air
    sliced = r_raise.slice_top_fraction(0.25)
    s_probs = sliced.combo_prob_map()
    assert _prob(s_probs, "8s", "8d") > 0.0
    assert _prob(s_probs, "Kd", "3s") == 0.0

    # River filtering stays exact/normalized and discounts missed draws
    river_board = ["Qc", "8h", "4h", "2d", "9s"]
    r_river = filter_range_for_board_action(
        base, river_board, OpponentAction.RAISE, bet_to_pot=1.0, street=Street.RIVER
    )
    rv_probs = r_river.combo_prob_map()
    assert abs(sum(rv_probs.values()) - 1.0) < 1e-9
    # Missed Ah Jh (Ace-high) is much less likely to pot-raise river than set of 8s or top pair QJ
    assert _prob(rv_probs, "8s", "8d") > _prob(rv_probs, "Ah", "Jh") * 5.0
    assert _prob(rv_probs, "Qd", "Js") > _prob(rv_probs, "Ah", "Jh") * 4.0
