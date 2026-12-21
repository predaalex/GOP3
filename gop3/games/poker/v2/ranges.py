"""169 canonical starting-hand ordering, 5-max preflop charts, and action-conditioned opponent ranges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from gop3.games.poker.v2.modes import GameMode, ModeProfile, get_mode_profile
from gop3.games.poker.v2.state import OpponentAction, Position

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
    ) -> "HandRange":
        """Include the strongest `pct`% of hands (with smooth partial weighting on the boundary hand)."""
        prof = profile or get_mode_profile(GameMode.CASH_5MAX)
        allowed = set(prof.ranks)
        valid_hands = [h for h in HAND_ORDER_169 if h[0] in allowed and h[1] in allowed]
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
        return cls(weights=w, description=f"top_{pct:.1f}pct")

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
    title: str = "",
    vpip: Optional[float] = None,
    pfr: Optional[float] = None,
    profile: Optional[ModeProfile] = None,
) -> HandRange:
    """Infer an opponent's preflop/prior hand range from their observed action, bet size in BBs, stack, and HUD."""
    prof = profile or get_mode_profile(GameMode.CASH_5MAX)
    up_title = title.upper()

    # GOP3 population title adjustments when HUD sample is small
    looseness_bonus = 0.0
    if "ON FIRE" in up_title:
        looseness_bonus += 8.0
    elif "SHARK" in up_title:
        looseness_bonus -= 3.0

    if vpip is not None:
        # Center around GOP3 typical 45% VPIP
        looseness_bonus += (vpip - 0.45) * 45.0

    if action == OpponentAction.ALL_IN or bet_to_bb >= 12.0:
        # Short stacks (< 10 BB) jam wider; deep stacks jamming >=25 BB hold tight premium ranges (~8.5%)
        if opp_stack_bb is not None and opp_stack_bb <= 10.0:
            pct = 24.0 + looseness_bonus
        elif bet_to_bb >= 25.0:
            pct = 8.5 + 0.4 * looseness_bonus
        else:
            pct = 14.0 + 0.5 * looseness_bonus
        return HandRange.top_percent(max(5.0, min(42.0, pct)), profile=prof, min_floor_weight=0.002)

    if action == OpponentAction.RAISE or bet_to_bb >= 2.2:
        base_pfr = (pfr * 100.0) if pfr is not None else 20.0
        size_tightening = max(0.0, (bet_to_bb - 3.0) * 1.5)
        pct = max(7.0, min(40.0, base_pfr + looseness_bonus - size_tightening))
        return HandRange.top_percent(pct, profile=prof, min_floor_weight=0.003)

    if action == OpponentAction.CALL:
        if bet_to_bb >= 2.2:
            # Cold-called a raise: capped at the very top (AA/KK usually 3-bet), concentrated in 4%..32%
            return HandRange.capped_band(
                trap_top_pct=3.5,
                max_top_pct=max(16.0, min(52.0, 32.0 + looseness_bonus)),
                trap_weight=0.25,
                tail_weight=0.03,
                profile=prof,
            )
        # Limped 1 BB: wide GOP3 recreational range
        return HandRange.capped_band(
            trap_top_pct=4.5,
            max_top_pct=max(30.0, min(80.0, 56.0 + looseness_bonus)),
            trap_weight=0.20,
            tail_weight=0.06,
            profile=prof,
        )

    if action == OpponentAction.CHECK:
        return HandRange.capped_band(
            trap_top_pct=5.0,
            max_top_pct=max(40.0, min(90.0, 68.0 + looseness_bonus)),
            trap_weight=0.25,
            tail_weight=0.10,
            profile=prof,
        )

    # Unobserved / blind yet to act: near-uniform with light trash discounting unless BB
    return HandRange.top_percent(max(55.0, min(100.0, 85.0 + looseness_bonus)), profile=prof, min_floor_weight=0.25)
