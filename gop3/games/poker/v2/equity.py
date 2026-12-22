"""Fast range-weighted equity engine, exact river enumerator, multiway tie-share, and side-pot EV math."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from phevaluator import evaluate_cards

from gop3.games.poker.v2.modes import GameMode, ModeProfile, get_mode_profile
from gop3.games.poker.v2.ranges import HandRange, WeightedComboRange

RangeLike = Union[
    HandRange,
    WeightedComboRange,
    Tuple[Sequence[Tuple[str, str]], np.ndarray],
]


def _resolve_combos_and_probs(
    opp_range: RangeLike,
    dead_cards: Iterable[str],
    profile: ModeProfile,
) -> Tuple[List[Tuple[str, str]], np.ndarray]:
    """Extract unblocked `(combos, probs)` from a `HandRange`, `WeightedComboRange`, or pre-weighted tuple."""
    if isinstance(opp_range, tuple):
        raw_combos, raw_probs = opp_range
        dead = set(dead_cards)
        combos: List[Tuple[str, str]] = []
        weights: List[float] = []
        for (c1, c2), w in zip(raw_combos, raw_probs):
            fw = float(w)
            if fw > 0.0 and c1 not in dead and c2 not in dead:
                combos.append((c1, c2))
                weights.append(fw)
        if not combos:
            deck = [c for c in profile.deck if c not in dead]
            for i in range(len(deck)):
                for j in range(i + 1, len(deck)):
                    combos.append((deck[i], deck[j]))
                    weights.append(1.0)
        arr = np.asarray(weights, dtype=np.float64)
        total = float(arr.sum())
        probs = arr / total if total > 0.0 else np.full(len(combos), 1.0 / max(1, len(combos)))
        return combos, probs
    return opp_range.available_combos(dead_cards=dead_cards, profile=profile)


@dataclass(frozen=True)
class EquityEstimate:
    """Result of an equity evaluation against 1..4 range-weighted opponents."""

    win_prob: float
    tie_prob: float
    tie_share: float
    lose_prob: float
    method: str
    samples_evaluated: int
    elapsed_ms: float

    @property
    def total_equity(self) -> float:
        """Expected fraction of contested pot won by Hero (`win_prob + tie_share`)."""
        return self.win_prob + self.tie_share


def exact_river_equity_1v1(
    hand: Sequence[str],
    board: Sequence[str],
    opp_range: RangeLike,
    profile: Optional[ModeProfile] = None,
) -> EquityEstimate:
    """Exact 0%-noise combinatorial equity on a 5-card river board against 1 weighted opponent range."""
    t0 = time.perf_counter()
    prof = profile or get_mode_profile(GameMode.CASH_5MAX)
    h_list = [c for c in hand if c]
    b_list = [c for c in board if c]
    assert len(h_list) == 2 and len(b_list) == 5

    hero_rank = evaluate_cards(b_list[0], b_list[1], b_list[2], b_list[3], b_list[4], h_list[0], h_list[1])
    combos, probs = _resolve_combos_and_probs(opp_range, dead_cards=h_list + b_list, profile=prof)

    win_w = 0.0
    tie_w = 0.0
    lose_w = 0.0
    b0, b1, b2, b3, b4 = b_list[0], b_list[1], b_list[2], b_list[3], b_list[4]

    for (c1, c2), w in zip(combos, probs):
        opp_rank = evaluate_cards(b0, b1, b2, b3, b4, c1, c2)
        if hero_rank < opp_rank:
            win_w += float(w)
        elif hero_rank == opp_rank:
            tie_w += float(w)
        else:
            lose_w += float(w)

    elapsed = (time.perf_counter() - t0) * 1000.0
    return EquityEstimate(
        win_prob=win_w,
        tie_prob=tie_w,
        tie_share=0.5 * tie_w,
        lose_prob=max(0.0, 1.0 - win_w - tie_w),
        method="exact_river_1v1",
        samples_evaluated=len(combos),
        elapsed_ms=elapsed,
    )


def estimate_range_equity(
    hand: Sequence[str],
    board: Sequence[str],
    opponent_ranges: Sequence[RangeLike],
    *,
    samples: int = 8_000,
    profile: Optional[ModeProfile] = None,
    seed: Optional[int] = None,
) -> EquityEstimate:
    """Compute Hero's equity against `len(opponent_ranges)` range-weighted opponents (exact on 1v1 river)."""
    t0 = time.perf_counter()
    prof = profile or get_mode_profile(GameMode.CASH_5MAX)
    h_list = [c for c in hand if c]
    b_list = [c for c in board if c]
    num_opps = len(opponent_ranges)

    if num_opps <= 0:
        return EquityEstimate(
            win_prob=1.0,
            tie_prob=0.0,
            tie_share=0.0,
            lose_prob=0.0,
            method="trivial_uncontested",
            samples_evaluated=0,
            elapsed_ms=0.0,
        )

    if len(b_list) == 5 and num_opps == 1:
        return exact_river_equity_1v1(h_list, b_list, opponent_ranges[0], profile=prof)

    known_dead = set(h_list) | set(b_list)
    remaining_deck = [c for c in prof.deck if c not in known_dead]
    card_to_bit = {card: (1 << idx) for idx, card in enumerate(prof.deck)}

    # Pre-expand each opponent's unblocked combos + bitmasks for O(1) collision checking
    opp_pools: List[Tuple[List[Tuple[str, str, int]], np.ndarray]] = []
    for rng_spec in opponent_ranges:
        combos, probs = _resolve_combos_and_probs(rng_spec, dead_cards=known_dead, profile=prof)
        masked = [(c1, c2, card_to_bit[c1] | card_to_bit[c2]) for c1, c2 in combos]
        opp_pools.append((masked, probs))

    rng = np.random.default_rng(seed)
    # Batch sample candidate indices upfront for speed
    batch_size = max(samples + 256, int(samples * 1.25))
    batched_choices = [
        rng.choice(len(pool), size=batch_size, replace=True, p=probs)
        for pool, probs in opp_pools
    ]
    cursors = [0] * num_opps

    needed_board = 5 - len(b_list)
    deck_with_bits = [(c, card_to_bit[c]) for c in remaining_deck]
    n_rem = len(deck_with_bits)

    wins = 0
    ties = 0
    tie_share_acc = 0.0
    losses = 0
    valid_trials = 0
    h0, h1 = h_list[0], h_list[1]

    while valid_trials < samples:
        used_mask = 0
        chosen_hands: List[Tuple[str, str]] = []
        collision = False

        for k in range(num_opps):
            pool, probs = opp_pools[k]
            cur = cursors[k]
            if cur >= len(batched_choices[k]):
                batched_choices[k] = rng.choice(len(pool), size=batch_size, replace=True, p=probs)
                cur = 0
            idx = int(batched_choices[k][cur])
            cursors[k] = cur + 1
            c1, c2, bit_pair = pool[idx]
            if used_mask & bit_pair:
                # Quick retry up to 6 times to resolve card collision without biasing marginal distributions heavily
                resolved = False
                for _ in range(6):
                    if cursors[k] >= len(batched_choices[k]):
                        batched_choices[k] = rng.choice(len(pool), size=batch_size, replace=True, p=probs)
                        cursors[k] = 0
                    alt_idx = int(batched_choices[k][cursors[k]])
                    cursors[k] += 1
                    ac1, ac2, abit = pool[alt_idx]
                    if not (used_mask & abit):
                        c1, c2, bit_pair = ac1, ac2, abit
                        resolved = True
                        break
                if not resolved:
                    collision = True
                    break
            used_mask |= bit_pair
            chosen_hands.append((c1, c2))

        if collision:
            continue

        # Sample remaining community board cards without replacement
        sim_board = list(b_list)
        if needed_board > 0:
            picked = 0
            while picked < needed_board:
                r_idx = int(rng.integers(0, n_rem))
                bc, bbit = deck_with_bits[r_idx]
                if not (used_mask & bbit):
                    used_mask |= bbit
                    sim_board.append(bc)
                    picked += 1

        sb0, sb1, sb2, sb3, sb4 = sim_board[0], sim_board[1], sim_board[2], sim_board[3], sim_board[4]
        my_rank = evaluate_cards(sb0, sb1, sb2, sb3, sb4, h0, h1)

        best_opp = 999_999
        tie_opps = 0
        for oc1, oc2 in chosen_hands:
            orank = evaluate_cards(sb0, sb1, sb2, sb3, sb4, oc1, oc2)
            if orank < best_opp:
                best_opp = orank
                tie_opps = 1
            elif orank == best_opp:
                tie_opps += 1

        if my_rank < best_opp:
            wins += 1
        elif my_rank == best_opp:
            ties += 1
            tie_share_acc += 1.0 / float(tie_opps + 1)
        else:
            losses += 1

        valid_trials += 1

    denom = float(max(1, valid_trials))
    elapsed = (time.perf_counter() - t0) * 1000.0
    return EquityEstimate(
        win_prob=wins / denom,
        tie_prob=ties / denom,
        tie_share=tie_share_acc / denom,
        lose_prob=losses / denom,
        method="range_monte_carlo",
        samples_evaluated=valid_trials,
        elapsed_ms=elapsed,
    )


def compute_layered_side_pot_ev(
    *,
    pot_before: float,
    hero_invest: float,
    caller_max_invests: Sequence[float],
    equity_by_Active_count: Callable[[int], float],
    rake_percent: float = 0.0,
    rake_cap: Optional[float] = None,
) -> float:
    """Compute exact net showdown EV across main pot + layered side pots + uncalled excess return.

    Args:
        pot_before: Chips already in the pot before Hero's current action.
        hero_invest: Total chips Hero puts in on this action (`call + raise_extra`).
        caller_max_invests: Maximum chips each continuing opponent can match on this action
            (e.g. `min(opp_remaining_stack, raise_extra)` for callers).
        equity_by_Active_count: Callback `k -> total_equity` (`win_prob + tie_share`) against `k` opponents.
    """
    if hero_invest <= 0 and not caller_max_invests:
        return equity_by_Active_count(1) * pot_before

    if not caller_max_invests:
        # Everyone folded -> Hero wins pot_before uncontested (and keeps hero_invest)
        return float(pot_before)

    # Sort continuing villains by how much they can match (ascending) to peel off main pot and side pots
    caps = sorted(max(0.0, float(c)) for c in caller_max_invests)
    max_opp_cap = caps[-1]
    effective_hero_risk = min(float(hero_invest), max_opp_cap)
    # Any uncalled bet above the deepest caller's stack is immediately returned to Hero!

    def _net_after_rake(amount: float) -> float:
        if rake_percent <= 0 or amount <= 0:
            return amount
        rk = amount * rake_percent
        if rake_cap is not None:
            rk = min(rk, rake_cap)
        return max(0.0, amount - rk)

    prev_level = 0.0
    expected_return = 0.0
    total_callers = len(caps)

    # Layer 0: existing pot_before + first non-zero slice (or pot_before alone if an all-in caller invests 0 more)
    # Group identical stack levels cleanly
    idx = 0
    first_layer = True
    while idx < total_callers:
        level = caps[idx]
        active_here = total_callers - idx  # number of villains contesting up to `level`
        hero_slice = max(0.0, min(effective_hero_risk, level) - prev_level)
        opp_slice = max(0.0, level - prev_level)

        layer_pot = (pot_before if first_layer else 0.0) + hero_slice + active_here * opp_slice
        first_layer = False
        if layer_pot > 0:
            eq = equity_by_Active_count(active_here)
            expected_return += eq * _net_after_rake(layer_pot)

        prev_level = level
        while idx < total_callers and abs(caps[idx] - level) < 1e-9:
            idx += 1

    if first_layer and pot_before > 0:
        expected_return += equity_by_Active_count(total_callers) * _net_after_rake(pot_before)

    return expected_return - effective_hero_risk
