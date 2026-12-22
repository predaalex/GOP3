"""Tests for Feature 06: 169-hand preflop ranges & board texture/draw analyzer."""

from __future__ import annotations

from gop3.games.poker.v2.board_texture import HandRole, analyze_board_and_hand
from gop3.games.poker.v2.modes import GameMode, get_mode_profile
from gop3.games.poker.v2.ranges import (
    HandRange,
    build_opponent_range,
    canonicalize_starting_hand,
    starting_hand_top_pct,
)
from gop3.games.poker.v2.state import OpponentAction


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
