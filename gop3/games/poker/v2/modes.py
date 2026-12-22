"""Pluggable GOP3 Poker game-mode profiles (Cash/Saloon 5-Max active primary target)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

STANDARD_SUITS: Tuple[str, ...] = ("c", "d", "h", "s")
STANDARD_RANKS: Tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
ROYAL_RANKS: Tuple[str, ...] = ("T", "J", "Q", "K", "A")


class GameMode(str, Enum):
    """Supported and planned GOP3 poker game modes."""

    CASH_5MAX = "cash_5max"
    SPIN_AND_PLAY = "spin_and_play"
    SIT_N_GO = "sit_n_go"
    ROYAL_POKER = "royal_poker"


@dataclass(frozen=True)
class ModeProfile:
    """Mode-specific deck, table geometry, EV risk parameters, and population fold priors."""

    mode: GameMode
    display_name: str
    max_seats: int
    ranks: Tuple[str, ...] = STANDARD_RANKS
    suits: Tuple[str, ...] = STANDARD_SUITS
    reloadable_chips: bool = True
    icm_risk_aversion: float = 0.0
    min_ev_edge_bb: float = 0.05
    # Pot-relative logistic continue curve: sigmoid(alpha - beta * (R / (pot + call)))
    base_fold_alpha: float = 0.15
    base_fold_beta: float = 1.65
    multiway_floor_base: float = 0.18
    multiway_floor_step: float = 0.04
    multiway_floor_cap: float = 0.36
    rake_percent: float = 0.0
    rake_cap: Optional[float] = None
    fully_tuned: bool = True

    @property
    def deck(self) -> Tuple[str, ...]:
        """Full card deck for this game mode (52 cards standard, 20 cards Royal Poker)."""
        return tuple(f"{r}{s}" for r in self.ranks for s in self.suits)

    @property
    def is_short_deck(self) -> bool:
        return len(self.ranks) < 13


MODE_PROFILES: Dict[GameMode, ModeProfile] = {
    GameMode.CASH_5MAX: ModeProfile(
        mode=GameMode.CASH_5MAX,
        display_name="Cash / Saloon 5-Max (Linear cEV)",
        max_seats=5,
        ranks=STANDARD_RANKS,
        reloadable_chips=True,
        icm_risk_aversion=0.0,
        min_ev_edge_bb=0.05,
        base_fold_alpha=0.15,
        base_fold_beta=1.65,
        multiway_floor_base=0.18,
        multiway_floor_step=0.04,
        multiway_floor_cap=0.36,
        rake_percent=0.07,
        rake_cap=None,
        fully_tuned=True,
    ),
    GameMode.SPIN_AND_PLAY: ModeProfile(
        mode=GameMode.SPIN_AND_PLAY,
        display_name="Spin & Play (3-Max Hyper-Turbo)",
        max_seats=3,
        ranks=STANDARD_RANKS,
        reloadable_chips=False,
        icm_risk_aversion=0.08,
        min_ev_edge_bb=0.10,
        base_fold_alpha=0.05,
        base_fold_beta=1.50,
        multiway_floor_base=0.20,
        multiway_floor_step=0.05,
        multiway_floor_cap=0.35,
        fully_tuned=False,
    ),
    GameMode.SIT_N_GO: ModeProfile(
        mode=GameMode.SIT_N_GO,
        display_name="Sit-n-Go Tournament (5-Max ICM)",
        max_seats=5,
        ranks=STANDARD_RANKS,
        reloadable_chips=False,
        icm_risk_aversion=0.18,
        min_ev_edge_bb=0.15,
        base_fold_alpha=0.0,
        base_fold_beta=1.75,
        multiway_floor_base=0.16,
        multiway_floor_step=0.04,
        multiway_floor_cap=0.32,
        fully_tuned=False,
    ),
    GameMode.ROYAL_POKER: ModeProfile(
        mode=GameMode.ROYAL_POKER,
        display_name="Royal Poker (5-Max 10-to-Ace Deck)",
        max_seats=5,
        ranks=ROYAL_RANKS,
        reloadable_chips=True,
        icm_risk_aversion=0.0,
        min_ev_edge_bb=0.08,
        base_fold_alpha=0.35,
        base_fold_beta=1.35,
        multiway_floor_base=0.24,
        multiway_floor_step=0.05,
        multiway_floor_cap=0.45,
        fully_tuned=False,
    ),
}


def get_mode_profile(mode: GameMode | str = GameMode.CASH_5MAX) -> ModeProfile:
    """Resolve a `GameMode` enum or string name to its `ModeProfile`."""
    resolved = mode if isinstance(mode, GameMode) else GameMode(mode.strip().lower())
    return MODE_PROFILES[resolved]
