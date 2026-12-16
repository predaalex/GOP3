"""Monte Carlo poker equity simulator powered by phevaluator."""

from __future__ import annotations

import random
from typing import List, Sequence

from phevaluator import evaluate_cards

SUITS = ["d", "s", "c", "h"]  # diamonds, spades, clubs, hearts
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K"]
DECK_ALL = [r + s for r in RANKS for s in SUITS]


def simulate(hand: Sequence[str], table: Sequence[str], opponents: int) -> int:
    """Run one randomized showdown simulation.

    Returns:
        0 = win, 1 = lose, 2 = tie/split.
    """
    hand_copy = list(hand)
    board = [c for c in table if c]

    used = set(hand_copy) | set(board)
    deck = [c for c in DECK_ALL if c not in used]
    random.shuffle(deck)

    opp_hands = [[deck.pop(), deck.pop()] for _ in range(opponents)]

    while len(board) < 5:
        board.append(deck.pop())

    my_rank = evaluate_cards(*(board + hand_copy))
    best_opp = min(evaluate_cards(*(board + oh)) for oh in opp_hands)

    if best_opp < my_rank:
        return 1
    if best_opp == my_rank:
        return 2
    return 0


def monte_carlo(
    hand: Sequence[str],
    table: Sequence[str],
    opponents: int = 1,
    samples: int = 100_000,
) -> List[float]:
    """Estimate [win_pct, lose_pct, tie_pct] over `samples` random deals."""
    counts = [0, 0, 0]
    for _ in range(samples):
        outcome = simulate(hand, table, opponents)
        counts[outcome] += 1
    total = float(samples)
    return [c / total for c in counts]
