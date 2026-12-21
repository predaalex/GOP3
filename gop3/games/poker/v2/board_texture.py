"""Board texture wetness, draw out counting, nut-blocker detection, and Hero hand-role classification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import List, Sequence, Set

from gop3.games.poker.v2.card_validator import RANK_ORDER_MAP, compute_made_hand_category
from gop3.games.poker.v2.modes import STANDARD_RANKS, STANDARD_SUITS
from gop3.games.poker.v2.state import Street, infer_street


class HandRole(str, Enum):
    """Tactical postflop/preflop role of Hero's hand on the current board."""

    NUT_VALUE = "nut_value"
    STRONG_VALUE = "strong_value"
    MEDIUM_SHOWDOWN = "medium_showdown"
    BLUFF_CATCHER = "bluff_catcher"
    COMBO_DRAW = "combo_draw"
    STRONG_DRAW = "strong_draw"
    WEAK_DRAW = "weak_draw"
    AIR = "air"


@dataclass(frozen=True)
class BoardAnalysis:
    """Comprehensive structural assessment of the community board and Hero's interaction with it."""

    street: Street
    wetness: float
    is_paired: bool
    is_trips_on_board: bool
    is_monotone: bool
    is_two_tone: bool
    is_rainbow: bool
    max_suit_count: int
    flush_possible: bool
    flush_draw_possible: bool
    straight_connectivity: float
    high_card_rank: int
    hero_made_category: str
    hero_has_overpair: bool
    hero_has_top_pair: bool
    hero_top_pair_kicker: int
    hero_flush_draw: bool
    hero_nut_flush_draw: bool
    hero_nut_suit_blocker: bool
    hero_oesd: bool
    hero_gutshot: bool
    hero_clean_outs: int
    hero_role: HandRole


def _count_straight_windows(board_ranks: Set[int]) -> float:
    """Return 0.0..1.0 measuring how tightly board cards cluster inside 5-rank straight windows."""
    if len(board_ranks) < 2:
        return 0.0
    ranks = set(board_ranks)
    if 14 in ranks:
        ranks.add(1)
    max_in_window = 0
    for low in range(1, 11):
        window = set(range(low, low + 5))
        max_in_window = max(max_in_window, len(ranks & window))
    # 2 cards in window -> 0.25, 3 cards -> 0.65, 4+ cards -> 1.0
    if max_in_window >= 4:
        return 1.0
    if max_in_window == 3:
        return 0.65
    if max_in_window == 2:
        return 0.25
    return 0.0


def _detect_straight_draws(all_cards: Sequence[str], board_cards: Sequence[str]) -> tuple[bool, bool, Set[int]]:
    """Detect whether Hero contributes to an Open-Ended/Double-Belly Straight Draw (>=8 outs / 2 completing ranks) or Gutshot (1 rank)."""
    if len(board_cards) < 3 or len(board_cards) >= 5:
        return False, False, set()

    current_cat = compute_made_hand_category(all_cards)
    if current_cat in ("STRAIGHT", "FLUSH", "FULL HOUSE", "FOUR OF A KIND", "STRAIGHT FLUSH", "ROYAL FLUSH"):
        return False, False, set()

    hero_ranks = {RANK_ORDER_MAP[c[0]] for c in all_cards[:2]}
    board_ranks = {RANK_ORDER_MAP[c[0]] for c in board_cards}
    combined = hero_ranks | board_ranks

    completing_ranks: Set[int] = set()
    for candidate_rank in range(2, 15):
        if candidate_rank in combined:
            continue
        test_set = set(combined) | {candidate_rank}
        if 14 in test_set:
            test_set.add(1)
        # Check if any 5-rank straight exists that uses at least one hero hole card rank
        hero_ext = set(hero_ranks) | ({1} if 14 in hero_ranks else set())
        for low in range(1, 11):
            win = set(range(low, low + 5))
            if win.issubset(test_set) and (win & hero_ext):
                completing_ranks.add(candidate_rank)
                break

    if len(completing_ranks) >= 2:
        return True, False, completing_ranks
    if len(completing_ranks) == 1:
        return False, True, completing_ranks
    return False, False, set()


def analyze_board_and_hand(hand: Sequence[str], board: Sequence[str]) -> BoardAnalysis:
    """Analyze board texture, draws, blockers, and Hero's tactical `HandRole` in <0.2ms."""
    valid_hand = [c for c in hand if len(c) == 2 and c[0] in RANK_ORDER_MAP]
    valid_board = [c for c in board if len(c) == 2 and c[0] in RANK_ORDER_MAP]
    street = infer_street(board)

    if not valid_board or len(valid_hand) < 2:
        made = compute_made_hand_category(valid_hand)
        h_ranks = sorted([RANK_ORDER_MAP[c[0]] for c in valid_hand], reverse=True) if len(valid_hand) == 2 else [0, 0]
        is_big_pair = len(valid_hand) == 2 and h_ranks[0] == h_ranks[1] and h_ranks[0] >= 11
        role = HandRole.STRONG_VALUE if is_big_pair else (HandRole.MEDIUM_SHOWDOWN if made == "PAIR" else HandRole.AIR)
        return BoardAnalysis(
            street=Street.PREFLOP,
            wetness=0.35,
            is_paired=False,
            is_trips_on_board=False,
            is_monotone=False,
            is_two_tone=False,
            is_rainbow=True,
            max_suit_count=0,
            flush_possible=False,
            flush_draw_possible=False,
            straight_connectivity=0.0,
            high_card_rank=max(h_ranks) if h_ranks else 0,
            hero_made_category=made,
            hero_has_overpair=False,
            hero_has_top_pair=False,
            hero_top_pair_kicker=0,
            hero_flush_draw=False,
            hero_nut_flush_draw=False,
            hero_nut_suit_blocker=False,
            hero_oesd=False,
            hero_gutshot=False,
            hero_clean_outs=0,
            hero_role=role,
        )

    b_ranks = [RANK_ORDER_MAP[c[0]] for c in valid_board]
    b_suits = [c[1] for c in valid_board]
    b_rank_counts = Counter(b_ranks)
    b_suit_counts = Counter(b_suits)

    max_rank_freq = max(b_rank_counts.values())
    is_paired = max_rank_freq >= 2
    is_trips_board = max_rank_freq >= 3

    max_suit_cnt = max(b_suit_counts.values())
    dominant_suit = max(b_suit_counts.items(), key=lambda kv: kv[1])[0]
    is_monotone = len(valid_board) >= 3 and max_suit_cnt >= 3 and len(b_suit_counts) == 1
    is_two_tone = max_suit_cnt == 2
    is_rainbow = max_suit_cnt == 1

    flush_possible = max_suit_cnt >= 3
    flush_draw_possible = len(valid_board) < 5 and max_suit_cnt >= 2
    conn = _count_straight_windows(set(b_ranks))

    # Wetness combines suit coordination + straight connectivity - pairedness dryness
    suit_wet = 0.45 if max_suit_cnt >= 3 else (0.25 if max_suit_cnt == 2 else 0.0)
    wetness = max(0.05, min(1.0, suit_wet + 0.50 * conn + (0.05 if max(b_ranks) >= 10 else 0.0) - (0.10 if is_paired else 0.0)))

    all_cards = valid_hand + valid_board
    made_cat = compute_made_hand_category(all_cards)
    board_made_cat = compute_made_hand_category(valid_board) if len(valid_board) >= 3 else "HIGH CARD"

    h_r1, h_r2 = RANK_ORDER_MAP[valid_hand[0][0]], RANK_ORDER_MAP[valid_hand[1][0]]
    max_b = max(b_ranks)
    has_overpair = (h_r1 == h_r2) and (h_r1 > max_b)
    has_top_pair = (not (h_r1 == h_r2)) and (max_b in (h_r1, h_r2)) and b_rank_counts[max_b] == 1
    tp_kicker = (h_r2 if h_r1 == max_b else h_r1) if has_top_pair else 0

    # Flush draws & nut suit blocker
    total_suit_counts = Counter(c[1] for c in all_cards)
    hero_suits = [c[1] for c in valid_hand]
    hero_flush_draw = False
    hero_nut_fd = False
    if len(valid_board) < 5 and made_cat not in ("FLUSH", "FULL HOUSE", "FOUR OF A KIND", "STRAIGHT FLUSH", "ROYAL FLUSH"):
        for s, cnt in total_suit_counts.items():
            if cnt == 4 and s in hero_suits:
                hero_flush_draw = True
                # Nut flush draw if Hero holds the highest un-dealt card of suit s (Ace, or King when Ace is on board)
                ace_on_board = f"A{s}" in valid_board
                if f"A{s}" in valid_hand or (ace_on_board and f"K{s}" in valid_hand):
                    hero_nut_fd = True

    hero_nut_blocker = flush_possible and (
        f"A{dominant_suit}" in valid_hand
        or (f"A{dominant_suit}" in valid_board and f"K{dominant_suit}" in valid_hand)
    )

    oesd, gutshot, st_completing_ranks = _detect_straight_draws(all_cards, valid_board)

    # Count clean outs on flop/turn (flush outs + non-overlapping straight outs)
    used = set(all_cards)
    out_cards: Set[str] = set()
    if len(valid_board) < 5:
        if hero_flush_draw:
            fd_suit = next(s for s, cnt in total_suit_counts.items() if cnt == 4 and s in hero_suits)
            for r_ch in STANDARD_RANKS:
                cand = f"{r_ch}{fd_suit}"
                if cand not in used:
                    out_cards.add(cand)
        for r_num in st_completing_ranks:
            r_ch = next(k for k, v in RANK_ORDER_MAP.items() if v == r_num)
            for s_ch in STANDARD_SUITS:
                cand = f"{r_ch}{s_ch}"
                if cand not in used:
                    out_cards.add(cand)
    clean_outs = len(out_cards)

    # Determine tactical HandRole (checking whether made category actually uses Hero's hole cards vs playing the board!)
    board_only_pair = is_paired and made_cat == "PAIR" and board_made_cat == "PAIR"
    board_only_two_pair = made_cat == "TWO PAIR" and board_made_cat == "TWO PAIR"

    if made_cat in ("ROYAL FLUSH", "STRAIGHT FLUSH", "FOUR OF A KIND", "FULL HOUSE"):
        role = HandRole.NUT_VALUE
    elif made_cat == "FLUSH":
        role = HandRole.NUT_VALUE if hero_nut_blocker else HandRole.STRONG_VALUE
    elif made_cat == "STRAIGHT":
        role = HandRole.STRONG_VALUE if not flush_possible else HandRole.MEDIUM_SHOWDOWN
    elif made_cat == "THREE OF A KIND" and not is_trips_board:
        role = HandRole.NUT_VALUE if (h_r1 == h_r2 and not flush_possible) else HandRole.STRONG_VALUE
    elif made_cat == "TWO PAIR" and not board_only_two_pair:
        if not is_paired:
            role = HandRole.STRONG_VALUE
        elif has_overpair or has_top_pair:
            role = HandRole.STRONG_VALUE if tp_kicker >= 11 or has_overpair else HandRole.MEDIUM_SHOWDOWN
        else:
            role = HandRole.BLUFF_CATCHER
    elif has_overpair:
        role = HandRole.STRONG_VALUE if h_r1 >= 12 or wetness < 0.55 else HandRole.MEDIUM_SHOWDOWN
    elif has_top_pair:
        if hero_flush_draw or oesd:
            role = HandRole.STRONG_VALUE
        elif tp_kicker >= 12:
            role = HandRole.STRONG_VALUE if wetness < 0.65 else HandRole.MEDIUM_SHOWDOWN
        else:
            role = HandRole.MEDIUM_SHOWDOWN
    elif hero_flush_draw and (oesd or gutshot):
        role = HandRole.COMBO_DRAW
    elif hero_nut_fd or hero_flush_draw or oesd or clean_outs >= 8:
        role = HandRole.STRONG_DRAW
    elif made_cat == "PAIR" and not board_only_pair:
        role = HandRole.BLUFF_CATCHER
    elif gutshot or clean_outs >= 4:
        role = HandRole.WEAK_DRAW
    else:
        # e.g. As Th on 8c 6h 3s 3d -> PAIR is strictly on the board (Hero just has Ace-high!)
        role = HandRole.BLUFF_CATCHER if max(h_r1, h_r2) == 14 and board_only_pair else HandRole.AIR

    return BoardAnalysis(
        street=street,
        wetness=round(wetness, 3),
        is_paired=is_paired,
        is_trips_on_board=is_trips_board,
        is_monotone=is_monotone,
        is_two_tone=is_two_tone,
        is_rainbow=is_rainbow,
        max_suit_count=max_suit_cnt,
        flush_possible=flush_possible,
        flush_draw_possible=flush_draw_possible,
        straight_connectivity=round(conn, 3),
        high_card_rank=max_b,
        hero_made_category=made_cat,
        hero_has_overpair=has_overpair,
        hero_has_top_pair=has_top_pair,
        hero_top_pair_kicker=tp_kicker,
        hero_flush_draw=hero_flush_draw,
        hero_nut_flush_draw=hero_nut_fd,
        hero_nut_suit_blocker=hero_nut_blocker,
        hero_oesd=oesd,
        hero_gutshot=gutshot,
        hero_clean_outs=clean_outs,
        hero_role=role,
    )
