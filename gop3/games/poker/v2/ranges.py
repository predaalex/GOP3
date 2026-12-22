"""169 canonical starting-hand ordering, 5-max preflop charts, and action-conditioned opponent ranges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from phevaluator import evaluate_cards

from gop3.games.poker.v2.modes import GameMode, ModeProfile, get_mode_profile
from gop3.games.poker.v2.state import OpponentAction, Position, Street, infer_street

RANK_VAL: Dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}
VAL_TO_RANK: Dict[int, str] = {v: k for k, v in RANK_VAL.items()}

# 169 canonical starting hands ordered from strongest to weakest for 5-max No-Limit Hold'em
# (blending multiway/heads-up raw equity + postflop playability/domination resistance).
HAND_ORDER_169: Tuple[str, ...] = (
    "AA", "KK", "QQ", "JJ", "AKs", "TT", "AQs", "AJs", "KQs", "AKo",
    "99", "ATs", "AQo", "KJs", "88", "QJs", "KTs", "A9s", "AJo", "QTs",
    "KQo", "77", "JTs", "A8s", "K9s", "ATo", "A5s", "66", "A7s", "KJo",
    "T9s", "A4s", "Q9s", "A6s", "55", "J9s", "QJo", "A3s", "K8s", "KTo",
    "98s", "T8s", "K7s", "A2s", "44", "QTo", "87s", "Q8s", "K6s", "A9o",
    "JTo", "J8s", "76s", "K5s", "33", "97s", "A8o", "K4s", "65s", "22",
    "T7s", "Q7s", "K9o", "86s", "54s", "K3s", "A7o", "75s", "Q6s", "A5o",
    "K2s", "J7s", "96s", "Q9o", "64s", "A6o", "Q5s", "T9o", "A4o", "53s",
    "85s", "J9o", "Q4s", "T6s", "A3o", "74s", "Q3s", "98o", "43s", "K8o",
    "J6s", "Q2s", "A2o", "63s", "87o", "95s", "J5s", "T8o", "K7o", "52s",
    "76o", "J4s", "84s", "K6o", "T5s", "42s", "J3s", "65o", "97o", "Q8o",
    "73s", "J2s", "K5o", "T4s", "94s", "54o", "86o", "32s", "62s", "J8o",
    "T3s", "K4o", "75o", "93s", "83s", "T2s", "K3o", "Q7o", "92s", "64o",
    "82s", "K2o", "T7o", "72s", "53o", "Q6o", "85o", "96o", "J7o", "Q5o",
    "74o", "43o", "Q4o", "63o", "T6o", "Q3o", "J6o", "52o", "84o", "95o",
    "Q2o", "42o", "J5o", "73o", "J4o", "T5o", "62o", "32o", "J3o", "94o",
    "83o", "T4o", "J2o", "93o", "72o", "T3o", "82o", "92o", "T2o",
)

assert len(HAND_ORDER_169) == 169 and len(set(HAND_ORDER_169)) == 169


def canonicalize_starting_hand(card1: str, card2: str) -> str:
    """Convert two 2-char cards (e.g. '2s', 'Qc') into canonical 169 notation ('Q2o', 'AKs', 'TT')."""
    r1, s1 = card1[0], card1[1]
    r2, s2 = card2[0], card2[1]
    v1, v2 = RANK_VAL[r1], RANK_VAL[r2]
    if v1 == v2:
        return f"{r1}{r2}"
    hi, lo = (r1, r2) if v1 > v2 else (r2, r1)
    suffix = "s" if s1 == s2 else "o"
    return f"{hi}{lo}{suffix}"


def combo_multiplicity(canonical: str) -> int:
    """Number of raw 2-card deck combinations for a canonical hand (6 pair, 4 suited, 12 offsuit)."""
    if len(canonical) == 2:
        return 6
    return 4 if canonical.endswith("s") else 12


def _build_cumulative_top_pct() -> Dict[str, float]:
    """Map each canonical hand to its cumulative top-percentage rank in [0.45, 100.0]."""
    total = 1326.0
    cum = 0.0
    out: Dict[str, float] = {}
    for h in HAND_ORDER_169:
        cum += combo_multiplicity(h)
        out[h] = (cum / total) * 100.0
    return out


CUMULATIVE_TOP_PCT_169: Dict[str, float] = _build_cumulative_top_pct()
HAND_RANK_INDEX_169: Dict[str, int] = {h: idx for idx, h in enumerate(HAND_ORDER_169)}


def starting_hand_top_pct(card1: str, card2: str) -> float:
    """Return where `(card1, card2)` sits in the 169 preflop distribution (smaller = stronger; AA ≈ 0.45%)."""
    can = canonicalize_starting_hand(card1, card2)
    return CUMULATIVE_TOP_PCT_169.get(can, 100.0)


def starting_hand_percentile_strength(card1: str, card2: str) -> float:
    """Return normalized strength in [0.0, 1.0] where AA = 1.0 and weakest = 0.0."""
    top_pct = starting_hand_top_pct(card1, card2)
    return max(0.0, min(1.0, 1.0 - (top_pct - 0.45) / 99.55))


# 5-Max Cash / Saloon Hero Preflop Thresholds (in top-% of hands)
HERO_RFI_TOP_PCT: Dict[Position, float] = {
    Position.UTG: 20.0,
    Position.CO: 29.0,
    Position.BTN: 45.0,
    Position.SB: 38.0,
    Position.BB: 32.0,
    Position.UNKNOWN: 23.0,
}

HERO_CALL_VS_OPEN_TOP_PCT: Dict[Position, float] = {
    Position.UTG: 12.0,
    Position.CO: 17.0,
    Position.BTN: 24.0,
    Position.SB: 16.0,
    Position.BB: 28.0,
    Position.UNKNOWN: 16.0,
}

HERO_3BET_TOP_PCT: Dict[Position, float] = {
    Position.UTG: 6.0,
    Position.CO: 8.0,
    Position.BTN: 10.5,
    Position.SB: 9.5,
    Position.BB: 8.5,
    Position.UNKNOWN: 7.0,
}

# ---------------------------------------------------------------------------
# 10-15 BB 5-Max Short-Stack Preflop Push/Fold & Linear Value-Open Charts
# ---------------------------------------------------------------------------
# At 10-15 BB with GOP3 ~7% cash rake, implied odds vanish: pocket pairs and
# dominating high cards (Ax, Kx, broadways) outperform low suited connectors
# and speculative gappers that bleed chips to rake and domination.
SHORT_STACK_HAND_ORDER_169: Tuple[str, ...] = (
    # Top 10.7%: premiums, strong pairs, big Ax, strong broadways
    "AA", "KK", "QQ", "JJ", "AKs", "TT", "AKo", "AQs", "99", "AJs",
    "AQo", "ATs", "88", "KQs", "AJo", "77", "A9s", "KJs", "ATo", "KQo",
    "66",
    # 11% - 21%: pairs, suited Ax, dominating Kx/Qx broadways
    "A8s", "KTs", "QJs", "A7s", "A5s", "55", "A9o", "KJo", "A6s", "A4s",
    "QTs", "A3s", "44", "A2s", "K9s", "A8o", "KTo", "JTs", "33", "A7o",
    "22",
    # 21% - 38%: playable offsuit Ax, Kx, high Qx/Jx (QJo = 21.6%, QTo = 27.0%)
    "QJo", "A5o", "K8s", "Q9s", "A6o", "A4o", "K7s", "A3o", "QTo", "K9o",
    "A2o", "J9s", "K6s", "K5s", "Q8s", "T9s", "JTo", "K8o", "K4s", "Q9o",
    "K7o", "K3s", "K2s", "J8s", "Q7s",
    # 38% - 58%: weaker Kx/Qx/Jx, medium suited connectors pushed well down (97s, 87s, 76s, 65s, 54s)
    "K6o", "Q6s", "T8s", "J9o", "Q8o", "Q5s", "K5o", "98s", "Q4s", "J7s",
    "K4o", "T9o", "Q3s", "Q2s", "K3o", "87s", "Q7o", "K2o", "97s", "T7s",
    "J8o", "J6s", "Q6o", "76s", "J5s", "86s", "T8o", "Q5o", "65s", "96s",
    # 58% - 100%: speculative rags & trash (zero implied odds at 10 BB)
    "J4s", "Q4o", "54s", "J7o", "T6s", "98o", "J3s", "Q3o", "75s", "J2s",
    "Q2o", "85s", "64s", "95s", "87o", "T7o", "T5s", "53s", "T4s", "97o",
    "74s", "J6o", "76o", "84s", "T3s", "T2s", "43s", "63s", "94s", "96o",
    "J5o", "86o", "52s", "65o", "T6o", "93s", "92s", "83s", "42s", "J4o",
    "54o", "73s", "82s", "62s", "J3o", "32s", "75o", "J2o", "85o", "72s",
    "64o", "T5o", "95o", "53o", "T4o", "74o", "84o", "43o", "T3o", "63o",
    "94o", "T2o", "52o", "93o", "83o", "42o", "73o", "92o", "82o", "62o",
    "32o", "72o",
)

assert len(SHORT_STACK_HAND_ORDER_169) == 169 and len(set(SHORT_STACK_HAND_ORDER_169)) == 169


def _build_cumulative_top_pct_for(order: Tuple[str, ...]) -> Dict[str, float]:
    total = 1326.0
    cum = 0.0
    out: Dict[str, float] = {}
    for h in order:
        cum += combo_multiplicity(h)
        out[h] = (cum / total) * 100.0
    return out


SHORT_STACK_CUMULATIVE_TOP_PCT_169: Dict[str, float] = _build_cumulative_top_pct_for(SHORT_STACK_HAND_ORDER_169)
SHORT_STACK_HAND_RANK_INDEX_169: Dict[str, int] = {h: idx for idx, h in enumerate(SHORT_STACK_HAND_ORDER_169)}


def short_stack_top_pct(card1: str, card2: str) -> float:
    """Return where `(card1, card2)` sits in the 10-15 BB short-stack domination ordering (AA ≈ 0.45%)."""
    can = canonicalize_starting_hand(card1, card2)
    return SHORT_STACK_CUMULATIVE_TOP_PCT_169.get(can, 100.0)


def is_short_stack_mode(effective_stack_bb: Optional[float], threshold_bb: float = 15.0) -> bool:
    """True when Hero's effective stack in big blinds is in 10-15 BB short-stack territory."""
    return effective_stack_bb is not None and effective_stack_bb <= threshold_bb


# Position-aware 10-15 BB linear value-open thresholds (cuts low suited connectors & dominated offsuit junk)
SHORT_STACK_OPEN_TOP_PCT: Dict[Position, float] = {
    Position.UTG: 11.0,
    Position.CO: 15.0,
    Position.BTN: 20.0,
    Position.SB: 18.0,
    Position.BB: 14.0,
    Position.UNKNOWN: 12.0,
}

# Position-aware <=12 BB open-push / jam thresholds (first-in steal jam vs blinds/limpers)
SHORT_STACK_PUSH_TOP_PCT: Dict[Position, float] = {
    Position.UTG: 12.5,
    Position.CO: 16.5,
    Position.BTN: 24.0,
    Position.SB: 26.0,
    Position.BB: 14.0,
    Position.UNKNOWN: 13.0,
}

# Position-aware 10-15 BB tight reshove / call-vs-raise thresholds (folds QJo, 97s, and dominated junk)
SHORT_STACK_CALL_SHOVE_TOP_PCT: Dict[Position, float] = {
    Position.UTG: 8.5,
    Position.CO: 10.0,
    Position.BTN: 12.0,
    Position.SB: 11.0,
    Position.BB: 14.5,
    Position.UNKNOWN: 9.5,
}


@dataclass(frozen=True)
class HandRange:
    """Weighted distribution over 169 canonical hands for range-conditioned simulation."""

    weights: Dict[str, float]
    description: str = "custom"

    @classmethod
    def uniform(cls, profile: Optional[ModeProfile] = None) -> "HandRange":
        prof = profile or get_mode_profile(GameMode.CASH_5MAX)
        allowed = set(prof.ranks)
        w = {h: 1.0 for h in HAND_ORDER_169 if h[0] in allowed and h[1] in allowed}
        return cls(weights=w, description="uniform_100pct")

    @classmethod
    def top_percent(
        cls,
        pct: float,
        profile: Optional[ModeProfile] = None,
        min_floor_weight: float = 0.0,
        *,
        short_stack_order: bool = False,
    ) -> "HandRange":
        """Include the strongest `pct`% of hands (with smooth partial weighting on the boundary hand)."""
        prof = profile or get_mode_profile(GameMode.CASH_5MAX)
        allowed = set(prof.ranks)
        order = SHORT_STACK_HAND_ORDER_169 if short_stack_order else HAND_ORDER_169
        valid_hands = [h for h in order if h[0] in allowed and h[1] in allowed]
        total_combos = float(sum(combo_multiplicity(h) for h in valid_hands))
        target_combos = max(1.0, total_combos * (max(0.5, min(100.0, pct)) / 100.0))

        w: Dict[str, float] = {}
        acc = 0.0
        for h in valid_hands:
            mult = float(combo_multiplicity(h))
            if acc + mult <= target_combos:
                w[h] = 1.0
            elif acc < target_combos:
                frac = (target_combos - acc) / mult
                w[h] = max(min_floor_weight, frac)
            elif min_floor_weight > 0.0:
                w[h] = min_floor_weight
            acc += mult
        suffix = "_ss" if short_stack_order else ""
        return cls(weights=w, description=f"top_{pct:.1f}pct{suffix}")

    @classmethod
    def capped_band(
        cls,
        *,
        trap_top_pct: float,
        max_top_pct: float,
        trap_weight: float = 0.20,
        tail_weight: float = 0.03,
        profile: Optional[ModeProfile] = None,
    ) -> "HandRange":
        """Build a capped calling/limping range where monster hands (`<= trap_top_pct`) mostly raised earlier."""
        prof = profile or get_mode_profile(GameMode.CASH_5MAX)
        allowed = set(prof.ranks)
        valid_hands = [h for h in HAND_ORDER_169 if h[0] in allowed and h[1] in allowed]
        total_combos = float(sum(combo_multiplicity(h) for h in valid_hands))

        w: Dict[str, float] = {}
        acc = 0.0
        for h in valid_hands:
            mult = float(combo_multiplicity(h))
            end_pct = ((acc + mult) / total_combos) * 100.0
            if end_pct <= trap_top_pct:
                w[h] = trap_weight
            elif end_pct <= max_top_pct:
                w[h] = 1.0
            elif tail_weight > 0.0:
                w[h] = tail_weight
            acc += mult
        return cls(weights=w, description=f"capped_{trap_top_pct:.0f}_to_{max_top_pct:.0f}pct")

    def slice_top_fraction(self, keep_fraction: float) -> "HandRange":
        """Filter this range to the strongest `keep_fraction` in (0, 1] — models villain's range when calling a raise."""
        frac = max(0.03, min(1.0, float(keep_fraction)))
        if frac >= 0.999:
            return self
        ordered = [(h, self.weights[h]) for h in HAND_ORDER_169 if self.weights.get(h, 0.0) > 0]
        total_mass = sum(combo_multiplicity(h) * wt for h, wt in ordered)
        if total_mass <= 0:
            return self

        target_mass = total_mass * frac
        sliced: Dict[str, float] = {}
        acc = 0.0
        for h, wt in ordered:
            mass = combo_multiplicity(h) * wt
            if acc + mass <= target_mass:
                sliced[h] = wt
            elif acc < target_mass:
                sliced[h] = wt * ((target_mass - acc) / mass)
            else:
                break
            acc += mass
        return HandRange(weights=sliced, description=f"{self.description}|top_{frac:.2f}")

    def available_combos(
        self,
        dead_cards: Iterable[str],
        profile: Optional[ModeProfile] = None,
    ) -> Tuple[List[Tuple[str, str]], np.ndarray]:
        """Expand active canonical weights into unblocked 2-card combos + normalized probability array."""
        prof = profile or get_mode_profile(GameMode.CASH_5MAX)
        dead: Set[str] = set(dead_cards)
        deck = [c for c in prof.deck if c not in dead]

        combos: List[Tuple[str, str]] = []
        raw_weights: List[float] = []
        n = len(deck)
        for i in range(n):
            c1 = deck[i]
            for j in range(i + 1, n):
                c2 = deck[j]
                can = canonicalize_starting_hand(c1, c2)
                wt = self.weights.get(can, 0.0)
                if wt > 0.0:
                    combos.append((c1, c2))
                    raw_weights.append(wt)

        if not combos:
            # Fallback to uniform over remaining deck if an extreme range happens to be 100% blocked
            for i in range(n):
                for j in range(i + 1, n):
                    combos.append((deck[i], deck[j]))
                    raw_weights.append(1.0)

        arr = np.asarray(raw_weights, dtype=np.float64)
        total = float(arr.sum())
        probs = arr / total if total > 0 else np.full(len(combos), 1.0 / max(1, len(combos)))
        return combos, probs


def build_opponent_range(
    *,
    action: OpponentAction = OpponentAction.NONE,
    bet_to_bb: float = 1.0,
    opp_stack_bb: Optional[float] = None,
    profile: Optional[ModeProfile] = None,
) -> HandRange:
    """Infer an opponent's preflop/prior hand range from their observed action, bet size in BBs, and stack."""
    prof = profile or get_mode_profile(GameMode.CASH_5MAX)

    if action == OpponentAction.ALL_IN or bet_to_bb >= 12.0:
        # Short stacks (< 10 BB) jam wider; deep stacks jamming >=25 BB hold tight premium ranges (~8.5%)
        if opp_stack_bb is not None and opp_stack_bb <= 10.0:
            pct = 24.0
        elif bet_to_bb >= 25.0:
            pct = 8.5
        else:
            pct = 14.0
        return HandRange.top_percent(max(5.0, min(42.0, pct)), profile=prof, min_floor_weight=0.002)

    if action == OpponentAction.RAISE or bet_to_bb >= 2.2:
        size_tightening = max(0.0, (bet_to_bb - 3.0) * 1.5)
        pct = max(7.0, min(40.0, 20.0 - size_tightening))
        return HandRange.top_percent(pct, profile=prof, min_floor_weight=0.003)

    if action == OpponentAction.CALL:
        if bet_to_bb >= 2.2:
            # Cold-called a raise: capped at the very top (AA/KK usually 3-bet), concentrated in 4%..32%
            return HandRange.capped_band(
                trap_top_pct=3.5,
                max_top_pct=32.0,
                trap_weight=0.25,
                tail_weight=0.03,
                profile=prof,
            )
        # Limped 1 BB: wide GOP3 recreational range
        return HandRange.capped_band(
            trap_top_pct=4.5,
            max_top_pct=56.0,
            trap_weight=0.20,
            tail_weight=0.06,
            profile=prof,
        )

    if action == OpponentAction.CHECK:
        return HandRange.capped_band(
            trap_top_pct=5.0,
            max_top_pct=68.0,
            trap_weight=0.25,
            tail_weight=0.10,
            profile=prof,
        )

    # Unobserved / blind yet to act: near-uniform with light trash discounting unless BB
    return HandRange.top_percent(85.0, profile=prof, min_floor_weight=0.25)


# ---------------------------------------------------------------------------
# Postflop Board-Connected Range Narrowing
# ---------------------------------------------------------------------------
_SUIT_INDEX: Dict[str, int] = {"c": 0, "d": 1, "h": 2, "s": 3}
_STRAIGHT_WINDOWS: Tuple[int, ...] = tuple(0b11111 << low for low in range(1, 11))

# Numeric strength ordering used both for combo classification and postflop `slice_top_fraction`
_CAT_STRENGTH: Dict[str, float] = {
    "MONSTER": 100.0,
    "TWO_PAIR": 85.0,
    "OVERPAIR": 75.0,
    "TOP_PAIR_STRONG": 68.0,
    "TOP_PAIR_WEAK": 58.0,
    "COMBO_DRAW": 52.0,
    "MIDDLE_PAIR": 46.0,
    "FLUSH_DRAW": 42.0,
    "OESD": 38.0,
    "BOTTOM_PAIR": 32.0,
    "GUTSHOT": 24.0,
    "OVERCARDS": 16.0,
    "AIR": 6.0,
}

# Re-weighting tables: multipliers applied to each combo's prior preflop weight
_POSTFLOP_MULT_RAISE_FLOP: Dict[str, float] = {
    "MONSTER": 1.00,
    "TWO_PAIR": 0.95,
    "OVERPAIR": 0.90,
    "TOP_PAIR_STRONG": 0.85,
    "TOP_PAIR_WEAK": 0.65,
    "MIDDLE_PAIR": 0.38,
    "BOTTOM_PAIR": 0.22,
    "COMBO_DRAW": 0.90,
    "FLUSH_DRAW": 0.72,
    "OESD": 0.68,
    "GUTSHOT": 0.38,
    "OVERCARDS": 0.26,
    "AIR": 0.16,
}

_POSTFLOP_MULT_RAISE_TURN: Dict[str, float] = {
    "MONSTER": 1.00,
    "TWO_PAIR": 0.96,
    "OVERPAIR": 0.92,
    "TOP_PAIR_STRONG": 0.86,
    "TOP_PAIR_WEAK": 0.62,
    "MIDDLE_PAIR": 0.28,
    "BOTTOM_PAIR": 0.15,
    "COMBO_DRAW": 0.85,
    "FLUSH_DRAW": 0.65,
    "OESD": 0.58,
    "GUTSHOT": 0.24,
    "OVERCARDS": 0.15,
    "AIR": 0.08,
}

_POSTFLOP_MULT_RAISE_RIVER: Dict[str, float] = {
    "MONSTER": 1.00,
    "TWO_PAIR": 0.96,
    "OVERPAIR": 0.90,
    "TOP_PAIR_STRONG": 0.82,
    "TOP_PAIR_WEAK": 0.55,
    "MIDDLE_PAIR": 0.24,
    "BOTTOM_PAIR": 0.11,
    "COMBO_DRAW": 0.10,
    "FLUSH_DRAW": 0.10,
    "OESD": 0.10,
    "GUTSHOT": 0.10,
    "OVERCARDS": 0.11,
    "AIR": 0.09,
}

_POSTFLOP_MULT_CALL_FLOP: Dict[str, float] = {
    "MONSTER": 0.65,
    "TWO_PAIR": 0.78,
    "OVERPAIR": 0.85,
    "TOP_PAIR_STRONG": 0.95,
    "TOP_PAIR_WEAK": 0.95,
    "MIDDLE_PAIR": 0.88,
    "BOTTOM_PAIR": 0.74,
    "COMBO_DRAW": 0.85,
    "FLUSH_DRAW": 0.88,
    "OESD": 0.82,
    "GUTSHOT": 0.60,
    "OVERCARDS": 0.46,
    "AIR": 0.20,
}

_POSTFLOP_MULT_CALL_TURN: Dict[str, float] = {
    "MONSTER": 0.65,
    "TWO_PAIR": 0.80,
    "OVERPAIR": 0.88,
    "TOP_PAIR_STRONG": 0.96,
    "TOP_PAIR_WEAK": 0.92,
    "MIDDLE_PAIR": 0.82,
    "BOTTOM_PAIR": 0.62,
    "COMBO_DRAW": 0.82,
    "FLUSH_DRAW": 0.84,
    "OESD": 0.76,
    "GUTSHOT": 0.44,
    "OVERCARDS": 0.26,
    "AIR": 0.10,
}

_POSTFLOP_MULT_CALL_RIVER: Dict[str, float] = {
    "MONSTER": 0.65,
    "TWO_PAIR": 0.86,
    "OVERPAIR": 0.92,
    "TOP_PAIR_STRONG": 0.96,
    "TOP_PAIR_WEAK": 0.85,
    "MIDDLE_PAIR": 0.65,
    "BOTTOM_PAIR": 0.40,
    "COMBO_DRAW": 0.12,
    "FLUSH_DRAW": 0.12,
    "OESD": 0.12,
    "GUTSHOT": 0.12,
    "OVERCARDS": 0.14,
    "AIR": 0.11,
}

_POSTFLOP_MULT_CHECK_FLOP_TURN: Dict[str, float] = {
    "MONSTER": 0.30,
    "TWO_PAIR": 0.38,
    "OVERPAIR": 0.45,
    "TOP_PAIR_STRONG": 0.50,
    "TOP_PAIR_WEAK": 0.72,
    "MIDDLE_PAIR": 0.92,
    "BOTTOM_PAIR": 0.96,
    "COMBO_DRAW": 0.60,
    "FLUSH_DRAW": 0.70,
    "OESD": 0.72,
    "GUTSHOT": 0.85,
    "OVERCARDS": 0.92,
    "AIR": 1.00,
}

_POSTFLOP_MULT_CHECK_RIVER: Dict[str, float] = {
    "MONSTER": 0.22,
    "TWO_PAIR": 0.30,
    "OVERPAIR": 0.38,
    "TOP_PAIR_STRONG": 0.45,
    "TOP_PAIR_WEAK": 0.68,
    "MIDDLE_PAIR": 0.92,
    "BOTTOM_PAIR": 0.96,
    "COMBO_DRAW": 1.00,
    "FLUSH_DRAW": 1.00,
    "OESD": 1.00,
    "GUTSHOT": 1.00,
    "OVERCARDS": 0.96,
    "AIR": 1.00,
}


@dataclass(frozen=True)
class WeightedComboRange:
    """Pre-weighted 2-card opponent combo distribution (e.g., board-connected postflop range)."""

    combos: Tuple[Tuple[str, str], ...]
    weights: np.ndarray
    strengths: np.ndarray
    description: str = "weighted_combos"

    def slice_top_fraction(self, keep_fraction: float) -> "WeightedComboRange":
        """Filter this combo distribution to the strongest `keep_fraction` in (0, 1] by postflop strength."""
        frac = max(0.03, min(1.0, float(keep_fraction)))
        if frac >= 0.999 or len(self.combos) == 0:
            return self
        total_mass = float(self.weights.sum())
        if total_mass <= 0.0:
            return self

        order = np.argsort(-self.strengths, kind="mergesort")
        target_mass = total_mass * frac
        new_weights = np.zeros_like(self.weights)
        acc = 0.0
        for idx in order:
            wt = float(self.weights[idx])
            if wt <= 0.0:
                continue
            if acc + wt <= target_mass:
                new_weights[idx] = wt
                acc += wt
            elif acc < target_mass:
                new_weights[idx] = target_mass - acc
                break
            else:
                break

        keep_mask = new_weights > 0.0
        if not np.any(keep_mask):
            return self
        kept_combos = tuple(c for c, m in zip(self.combos, keep_mask) if m)
        return WeightedComboRange(
            combos=kept_combos,
            weights=new_weights[keep_mask],
            strengths=self.strengths[keep_mask],
            description=f"{self.description}|top_{frac:.2f}",
        )

    def available_combos(
        self,
        dead_cards: Iterable[str],
        profile: Optional[ModeProfile] = None,
    ) -> Tuple[List[Tuple[str, str]], np.ndarray]:
        """Return unblocked 2-card combos + normalized probability array."""
        dead: Set[str] = set(dead_cards)
        combos: List[Tuple[str, str]] = []
        raw_w: List[float] = []
        for (c1, c2), wt in zip(self.combos, self.weights):
            if wt > 0.0 and c1 not in dead and c2 not in dead:
                combos.append((c1, c2))
                raw_w.append(float(wt))

        if not combos:
            prof = profile or get_mode_profile(GameMode.CASH_5MAX)
            deck = [c for c in prof.deck if c not in dead]
            n = len(deck)
            for i in range(n):
                for j in range(i + 1, n):
                    combos.append((deck[i], deck[j]))
                    raw_w.append(1.0)

        arr = np.asarray(raw_w, dtype=np.float64)
        total = float(arr.sum())
        probs = arr / total if total > 0.0 else np.full(len(combos), 1.0 / max(1, len(combos)))
        return combos, probs

    def combo_prob_map(self, dead_cards: Iterable[str] = ()) -> Dict[Tuple[str, str], float]:
        """Convenience dict mapping normalized `(c1, c2)` pairs to probability mass (for inspection/tests)."""
        combos, probs = self.available_combos(dead_cards=dead_cards)
        return {pair: float(p) for pair, p in zip(combos, probs)}

    def canonical_prob_map(self, dead_cards: Iterable[str] = ()) -> Dict[str, float]:
        """Aggregate probability mass by canonical 169 hand notation (e.g. 'AA', 'K2o', '98s')."""
        combos, probs = self.available_combos(dead_cards=dead_cards)
        out: Dict[str, float] = {}
        for (c1, c2), p in zip(combos, probs):
            can = canonicalize_starting_hand(c1, c2)
            out[can] = out.get(can, 0.0) + float(p)
        return out


def _classify_postflop_combo(
    r1: int,
    s1_idx: int,
    r2: int,
    s2_idx: int,
    *,
    board_rank_counts: Dict[int, int],
    board_suit_counts: Tuple[int, int, int, int],
    board_mask: int,
    board_max: int,
    board_min: int,
    board_sorted_unique: Tuple[int, ...],
    board_is_paired: bool,
    board_max_rank_freq: int,
    can_draw: bool,
    river_rank_override: Optional[int] = None,
) -> Tuple[str, float]:
    """Fast integer-based classifier returning `(category, numeric_strength)` for one combo on `board`."""
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    is_pp = r1 == r2
    kicker_bonus = (hi * 0.12 + lo * 0.02)

    # Flush / flush draw check
    sc0, sc1, sc2, sc3 = board_suit_counts
    suited_same = s1_idx == s2_idx
    if suited_same:
        s_cnt = (sc0, sc1, sc2, sc3)[s1_idx] + 2
        has_flush = s_cnt >= 5
        has_fd = can_draw and s_cnt == 4
    else:
        cnt1 = (sc0, sc1, sc2, sc3)[s1_idx] + 1
        cnt2 = (sc0, sc1, sc2, sc3)[s2_idx] + 1
        has_flush = (cnt1 >= 5) or (cnt2 >= 5)
        has_fd = can_draw and ((cnt1 == 4) or (cnt2 == 4))

    # Straight / straight draw check via bitmasks
    hole_mask = (1 << r1) | (1 << r2)
    hole_ext = hole_mask | (2 if (r1 == 14 or r2 == 14) else 0)
    board_ext = board_mask | (2 if (board_mask & (1 << 14)) else 0)
    comb_ext = board_ext | hole_ext
    has_straight = any((comb_ext & w) == w and (w & hole_ext) != 0 for w in _STRAIGHT_WINDOWS)

    if river_rank_override is not None:
        # Exact phevaluator class on river: 1..10 SF, <=166 quads, <=322 FH, <=1599 flush, <=1609 straight, <=2467 trips, <=3325 2p
        if river_rank_override <= 2467:
            # Make sure trips aren't strictly sitting on the board when combo misses
            if river_rank_override <= 1609 or (hi in board_rank_counts or lo in board_rank_counts):
                return "MONSTER", 100.0 + (7462.0 - river_rank_override) * 0.005

    # Made hand using at least one hole card
    cnt_hi = board_rank_counts.get(hi, 0)
    cnt_lo = board_rank_counts.get(lo, 0) if not is_pp else cnt_hi

    if has_flush or has_straight:
        return "MONSTER", _CAT_STRENGTH["MONSTER"] + kicker_bonus
    if is_pp and cnt_hi >= 1:
        # Set / quads / full house
        return "MONSTER", _CAT_STRENGTH["MONSTER"] + 1.0 + kicker_bonus
    if is_pp and board_max_rank_freq >= 3:
        # Pocket pair + trips on board makes a full house
        return "MONSTER", _CAT_STRENGTH["MONSTER"] + 5.0 + kicker_bonus
    if (not is_pp) and (cnt_hi >= 2 or cnt_lo >= 2):
        # Trips / full house / quads
        return "MONSTER", _CAT_STRENGTH["MONSTER"] + 0.5 + kicker_bonus
    if (not is_pp) and cnt_hi >= 1 and cnt_lo >= 1:
        return "TWO_PAIR", _CAT_STRENGTH["TWO_PAIR"] + kicker_bonus
    if is_pp and board_is_paired and board_max_rank_freq == 2:
        # Pocket pair + paired board makes two pair (overpair-based or underpair-based)
        if hi > board_max:
            return "TWO_PAIR", _CAT_STRENGTH["TWO_PAIR"] + 2.0 + kicker_bonus
        return "TWO_PAIR", _CAT_STRENGTH["TWO_PAIR"] + kicker_bonus

    # Straight draws (only on flop/turn when no made straight)
    has_oesd = False
    has_gutshot = False
    if can_draw:
        completing_bits = 0
        for w in _STRAIGHT_WINDOWS:
            if (w & hole_ext) == 0:
                continue
            missing = w & ~comb_ext
            if missing != 0 and (missing & (missing - 1)) == 0:
                norm_bit = (1 << 14) if missing == 2 else missing
                completing_bits |= norm_bit
        n_comp = completing_bits.bit_count()
        if n_comp >= 2:
            has_oesd = True
        elif n_comp == 1:
            has_gutshot = True

    if is_pp:
        if hi > board_max:
            return "OVERPAIR", _CAT_STRENGTH["OVERPAIR"] + kicker_bonus
        if hi > board_min:
            return "MIDDLE_PAIR", _CAT_STRENGTH["MIDDLE_PAIR"] + kicker_bonus
        return "BOTTOM_PAIR", _CAT_STRENGTH["BOTTOM_PAIR"] + kicker_bonus

    # One pair using a single hole card
    paired_rank = 0
    kicker = 0
    if cnt_hi == 1:
        paired_rank = hi
        kicker = lo
    elif cnt_lo == 1:
        paired_rank = lo
        kicker = hi

    if paired_rank > 0:
        if paired_rank == board_max:
            if has_fd or has_oesd:
                return "TOP_PAIR_STRONG", _CAT_STRENGTH["TOP_PAIR_STRONG"] + 2.5 + kicker * 0.1
            if kicker >= 11:
                return "TOP_PAIR_STRONG", _CAT_STRENGTH["TOP_PAIR_STRONG"] + kicker * 0.1
            return "TOP_PAIR_WEAK", _CAT_STRENGTH["TOP_PAIR_WEAK"] + kicker * 0.1
        if has_fd and (has_oesd or has_gutshot):
            return "COMBO_DRAW", _CAT_STRENGTH["COMBO_DRAW"] + 3.0 + kicker_bonus
        if has_fd:
            return "FLUSH_DRAW", _CAT_STRENGTH["FLUSH_DRAW"] + 3.0 + kicker_bonus
        if paired_rank > board_min or (len(board_sorted_unique) >= 2 and paired_rank == board_sorted_unique[-2]):
            return "MIDDLE_PAIR", _CAT_STRENGTH["MIDDLE_PAIR"] + paired_rank * 0.1 + kicker * 0.05
        return "BOTTOM_PAIR", _CAT_STRENGTH["BOTTOM_PAIR"] + kicker * 0.08

    # Unpaired draws and high cards
    if has_fd and (has_oesd or has_gutshot):
        return "COMBO_DRAW", _CAT_STRENGTH["COMBO_DRAW"] + kicker_bonus
    if has_fd:
        return "FLUSH_DRAW", _CAT_STRENGTH["FLUSH_DRAW"] + kicker_bonus
    if has_oesd:
        return "OESD", _CAT_STRENGTH["OESD"] + kicker_bonus
    if has_gutshot:
        return "GUTSHOT", _CAT_STRENGTH["GUTSHOT"] + kicker_bonus
    if hi > board_max and lo > board_max:
        return "OVERCARDS", _CAT_STRENGTH["OVERCARDS"] + kicker_bonus
    if hi == 14:
        return "OVERCARDS", _CAT_STRENGTH["OVERCARDS"] - 2.0 + kicker_bonus
    return "AIR", _CAT_STRENGTH["AIR"] + kicker_bonus


def _postflop_action_multiplier(
    category: str,
    action: OpponentAction,
    bet_to_pot: float,
    street: Street,
) -> float:
    """Return likelihood multiplier in [0.02, 1.0] for `category` taking `action` on `street`."""
    is_river = street == Street.RIVER
    is_turn = street == Street.TURN

    if action in (OpponentAction.RAISE, OpponentAction.ALL_IN):
        table = (
            _POSTFLOP_MULT_RAISE_RIVER
            if is_river
            else (_POSTFLOP_MULT_RAISE_TURN if is_turn else _POSTFLOP_MULT_RAISE_FLOP)
        )
        mult = table[category]
        # Polarize slightly more on larger bet sizes (> 0.75x pot) or shoves
        size_pressure = max(0.0, bet_to_pot - 0.75)
        if action == OpponentAction.ALL_IN:
            size_pressure = max(size_pressure, 0.75)
        if size_pressure > 0.0 and category in (
            "MIDDLE_PAIR", "BOTTOM_PAIR", "GUTSHOT", "OVERCARDS", "AIR", "TOP_PAIR_WEAK"
        ):
            mult /= 1.0 + 0.35 * size_pressure
        elif action == OpponentAction.ALL_IN and category in ("MONSTER", "TWO_PAIR", "OVERPAIR", "COMBO_DRAW"):
            mult = min(1.0, mult * 1.05)
        return max(0.02, min(1.0, mult))

    if action == OpponentAction.CALL:
        table = (
            _POSTFLOP_MULT_CALL_RIVER
            if is_river
            else (_POSTFLOP_MULT_CALL_TURN if is_turn else _POSTFLOP_MULT_CALL_FLOP)
        )
        mult = table[category]
        # Calling a bigger bet (> 0.75x pot) sheds weak air and weak gutshots
        size_pressure = max(0.0, bet_to_pot - 0.75)
        if size_pressure > 0.0 and category in ("BOTTOM_PAIR", "GUTSHOT", "OVERCARDS", "AIR"):
            mult /= 1.0 + 0.40 * size_pressure
        return max(0.02, min(1.0, mult))

    if action == OpponentAction.CHECK:
        table = _POSTFLOP_MULT_CHECK_RIVER if is_river else _POSTFLOP_MULT_CHECK_FLOP_TURN
        return table[category]

    return 1.0


def filter_range_for_board_action(
    base_range: HandRange,
    board: Sequence[str],
    action: OpponentAction,
    bet_to_pot: float = 0.0,
    street: Optional[Street] = None,
    *,
    dead_cards: Optional[Iterable[str]] = None,
    profile: Optional[ModeProfile] = None,
) -> WeightedComboRange:
    """Re-weight every unblocked 2-card combo in `base_range` by how it connects with `board` given `action`.

    - `RAISE` / `ALL_IN`: up-weights pairs (esp. top pair+/overpair), two-pair+, sets/monsters, and strong draws;
      heavily discounts missed air and weak underpairs.
    - `CALL`: up-weights pairs and draws while slightly capping monster raises.
    - `CHECK`: caps top monsters/two-pair/overpairs while retaining medium/weak pairs, draws, and air.
    """
    prof = profile or get_mode_profile(GameMode.CASH_5MAX)
    valid_board = [c for c in board if len(c) == 2 and c[0] in RANK_VAL and c[1] in _SUIT_INDEX]
    eff_street = street if street is not None else infer_street(valid_board, prof)

    dead: Set[str] = set(valid_board)
    if dead_cards is not None:
        dead.update(dead_cards)

    base_combos, base_probs = base_range.available_combos(dead_cards=dead, profile=prof)
    if len(valid_board) < 3 or eff_street in (Street.PREFLOP, Street.INVALID) or action in (OpponentAction.NONE, OpponentAction.FOLD):
        strengths = np.asarray(
            [1.0 - (starting_hand_top_pct(c1, c2) / 100.0) for c1, c2 in base_combos],
            dtype=np.float64,
        )
        return WeightedComboRange(
            combos=tuple(base_combos),
            weights=base_probs.astype(np.float64, copy=True),
            strengths=strengths,
            description=base_range.description,
        )

    b_ranks = [RANK_VAL[c[0]] for c in valid_board]
    b_suits = [_SUIT_INDEX[c[1]] for c in valid_board]
    b_rank_counts: Dict[int, int] = {}
    for rv in b_ranks:
        b_rank_counts[rv] = b_rank_counts.get(rv, 0) + 1
    sc = [0, 0, 0, 0]
    for si in b_suits:
        sc[si] += 1
    b_suit_counts = (sc[0], sc[1], sc[2], sc[3])
    b_mask = 0
    for rv in b_ranks:
        b_mask |= 1 << rv
    b_sorted_unique = tuple(sorted(b_rank_counts.keys()))
    b_max = b_sorted_unique[-1]
    b_min = b_sorted_unique[0]
    b_max_freq = max(b_rank_counts.values())
    b_is_paired = b_max_freq >= 2
    can_draw = len(valid_board) < 5
    is_river = len(valid_board) == 5
    b0, b1, b2, b3, b4 = (valid_board + ["", "", "", "", ""])[:5]

    new_w = np.empty(len(base_combos), dtype=np.float64)
    strengths = np.empty(len(base_combos), dtype=np.float64)
    clamped_b2p = max(0.0, float(bet_to_pot))

    for i, (c1, c2) in enumerate(base_combos):
        r_override = evaluate_cards(b0, b1, b2, b3, b4, c1, c2) if is_river else None
        cat, st = _classify_postflop_combo(
            RANK_VAL[c1[0]],
            _SUIT_INDEX[c1[1]],
            RANK_VAL[c2[0]],
            _SUIT_INDEX[c2[1]],
            board_rank_counts=b_rank_counts,
            board_suit_counts=b_suit_counts,
            board_mask=b_mask,
            board_max=b_max,
            board_min=b_min,
            board_sorted_unique=b_sorted_unique,
            board_is_paired=b_is_paired,
            board_max_rank_freq=b_max_freq,
            can_draw=can_draw,
            river_rank_override=r_override,
        )
        mult = _postflop_action_multiplier(cat, action, clamped_b2p, eff_street)
        new_w[i] = float(base_probs[i]) * mult
        strengths[i] = st

    total = float(new_w.sum())
    if total > 0.0:
        new_w /= total
    else:
        new_w = base_probs.astype(np.float64, copy=True)

    tag = f"{base_range.description}|board_{eff_street.value.lower()}_{action.value.lower()}"
    if clamped_b2p > 0.0:
        tag += f"_{clamped_b2p:.2f}p"
    return WeightedComboRange(
        combos=tuple(base_combos),
        weights=new_w,
        strengths=strengths,
        description=tag,
    )
