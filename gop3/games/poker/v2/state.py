"""Rich typed table, seat, position, and street state models for Poker v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gop3.games.poker.models import PokerTableState
from gop3.games.poker.v2.modes import GameMode, ModeProfile, get_mode_profile

HERO_SEAT_ID: int = 4  # Seats 0..3 clockwise around table, Seat 4 = bottom-center Hero


class Position(str, Enum):
    """5-Max Texas Hold'em table positions."""

    SB = "SB"
    BB = "BB"
    UTG = "UTG"
    CO = "CO"
    BTN = "BTN"
    UNKNOWN = "UNKNOWN"

    @property
    def is_late_position(self) -> bool:
        return self in (Position.BTN, Position.CO)

    @property
    def postflop_order(self) -> int:
        """Acting order postflop (0 acts first OOP, 4 acts last IP)."""
        order = {
            Position.SB: 0,
            Position.BB: 1,
            Position.UTG: 2,
            Position.UNKNOWN: 2,
            Position.CO: 3,
            Position.BTN: 4,
        }
        return order[self]


class Street(str, Enum):
    """Betting round inferred from community card count."""

    PREFLOP = "PREFLOP"
    FLOP = "FLOP"
    TURN = "TURN"
    RIVER = "RIVER"
    INVALID = "INVALID"

    @property
    def streets_remaining(self) -> int:
        mapping = {
            Street.PREFLOP: 3,
            Street.FLOP: 2,
            Street.TURN: 1,
            Street.RIVER: 0,
            Street.INVALID: 0,
        }
        return mapping[self]


class OpponentAction(str, Enum):
    """Per-seat action badge rendered under GOP3 player nameplates."""

    NONE = "NONE"
    FOLD = "FOLD"
    CHECK = "CHECK"
    CALL = "CALL"
    RAISE = "RAISE"
    ALL_IN = "ALL_IN"


def is_valid_card_code(card: str, profile: Optional[ModeProfile] = None) -> bool:
    """Return True if `card` is a valid 2-character rank+suit code (e.g. 'As', 'Td')."""
    if not isinstance(card, str) or len(card) != 2:
        return False
    prof = profile or get_mode_profile(GameMode.CASH_5MAX)
    return card[0] in prof.ranks and card[1] in prof.suits


def infer_street(board: Sequence[str], profile: Optional[ModeProfile] = None) -> Street:
    """Infer betting street from non-empty board cards, returning INVALID for partial reads (1 or 2 cards)."""
    prof = profile or get_mode_profile(GameMode.CASH_5MAX)
    non_empty = [c for c in board if c]
    if any(not is_valid_card_code(c, prof) for c in non_empty):
        return Street.INVALID
    count = len(non_empty)
    if count == 0:
        return Street.PREFLOP
    if count == 3:
        return Street.FLOP
    if count == 4:
        return Street.TURN
    if count == 5:
        return Street.RIVER
    return Street.INVALID


@dataclass
class SeatTelemetry:
    """Full visual telemetry extracted for one opponent seat (0..3)."""

    seat_id: int
    is_occupied: bool = True
    has_cards: bool = False
    card_score: float = 0.0
    is_dealer: bool = False
    stack: Optional[int] = None
    street_bet: Optional[int] = None
    last_action: OpponentAction = OpponentAction.NONE
    raw_ocr: Dict[str, str] = field(default_factory=dict)

    @property
    def is_active_in_hand(self) -> bool:
        """True if this seat is genuinely occupied and still holds live cards (or went all-in)."""
        if not self.is_occupied:
            return False
        if self.last_action == OpponentAction.FOLD:
            return False
        return self.has_cards or self.last_action == OpponentAction.ALL_IN

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "seat_id": self.seat_id,
            "is_occupied": self.is_occupied,
            "has_cards": self.has_cards,
            "card_score": round(self.card_score, 3),
            "is_dealer": self.is_dealer,
            "is_active": self.is_active_in_hand,
            "stack": self.stack,
            "street_bet": self.street_bet,
            "last_action": self.last_action.value,
            "raw_ocr": dict(self.raw_ocr),
        }


@dataclass
class RichTableState:
    """Complete Poker v2 snapshot combining core values, card verification, and seat telemetry."""

    mode: GameMode = GameMode.CASH_5MAX
    bank_balance: Optional[int] = None
    my_money: Optional[int] = None
    pot: Optional[int] = None
    call_amount: Optional[int] = None
    hand: List[str] = field(default_factory=list)
    mini_hand: List[str] = field(default_factory=list)
    hand_rank_label: str = ""
    board: List[str] = field(default_factory=list)
    opponents: int = 0
    hero_street_bet: Optional[int] = None
    hero_is_dealer: bool = False
    dealer_seat: Optional[int] = None
    hero_position: Position = Position.UNKNOWN
    players_behind: int = 0
    inferred_bb: Optional[int] = None
    min_raise: Optional[int] = None
    seats: List[SeatTelemetry] = field(default_factory=list)
    card_scores: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    ocr_confidences: Dict[str, float] = field(default_factory=dict)
    raw_ocr: Dict[str, str] = field(default_factory=dict)
    validation_errors: List[str] = field(default_factory=list)

    @property
    def profile(self) -> ModeProfile:
        return get_mode_profile(self.mode)

    @property
    def total_wealth(self) -> Optional[int]:
        """Total Hero chips across top-left bankroll + table stack + current street bet."""
        if self.bank_balance is None or self.my_money is None:
            return None
        return self.bank_balance + self.my_money + max(0, self.hero_street_bet or 0)

    @property
    def valid_hand(self) -> List[str]:
        prof = self.profile
        return [c for c in self.hand if is_valid_card_code(c, prof)]

    @property
    def valid_board(self) -> List[str]:
        prof = self.profile
        return [c for c in self.board if is_valid_card_code(c, prof)]

    @property
    def street(self) -> Street:
        return infer_street(self.board, self.profile)

    @property
    def active_seats(self) -> List[SeatTelemetry]:
        return [s for s in self.seats if s.is_active_in_hand]

    @property
    def max_active_opponent_stack(self) -> Optional[int]:
        """Largest remaining stack (+ additional street bet excess) among active opponents, if readable."""
        known = [s.stack for s in self.active_seats if s.stack is not None]
        if not known:
            return None
        # Add any amount already put out on the street that Hero hasn't matched yet (covered by call_amount)
        call_val = self.call_amount or 0
        return max(known) + call_val

    @property
    def effective_stack(self) -> Optional[int]:
        """True effective stack Hero can risk/win against the deepest active opponent."""
        if self.my_money is None:
            return None
        opp_cap = self.max_active_opponent_stack
        if opp_cap is None:
            return self.my_money
        return min(self.my_money, opp_cap)

    @property
    def spr(self) -> Optional[float]:
        """Stack-to-Pot Ratio (effective remaining stack after calling / pot after calling)."""
        eff = self.effective_stack
        if eff is None or self.pot is None:
            return None
        call_val = self.call_amount or 0
        remaining_after_call = max(0, eff - call_val)
        pot_after_call = max(1, self.pot + call_val)
        return remaining_after_call / float(pot_after_call)

    @property
    def hero_eligible_pot(self) -> Optional[int]:
        """Current pot minus any opponent street-bet excess above Hero's total possible commitment."""
        if self.pot is None:
            return None
        if self.my_money is None:
            return self.pot
        hero_commit_cap = self.my_money + max(0, self.hero_street_bet or 0)
        # Ignore physically impossible OCR outliers where a single seat's street_bet exceeds the entire pot
        unmatched_excess = sum(
            max(0, s.street_bet - hero_commit_cap)
            for s in self.seats
            if s.street_bet is not None and s.street_bet <= self.pot
        )
        return max(0, self.pot - unmatched_excess)

    @property
    def pot_odds(self) -> Optional[float]:
        """Required break-even equity to call (`effective_call / (hero_eligible_pot + effective_call)`)."""
        elig_pot = self.hero_eligible_pot
        if elig_pot is None or self.call_amount is None:
            return None
        if self.call_amount <= 0:
            return 0.0
        eff_call = min(self.call_amount, self.my_money) if self.my_money is not None else self.call_amount
        denom = elig_pot + eff_call
        return (eff_call / float(denom)) if denom > 0 else 0.0

    def validate(self) -> List[str]:
        """Run structural integrity checks and populate `self.validation_errors`."""
        errors: List[str] = []
        prof = self.profile

        if self.pot is None or self.pot < 0:
            errors.append(f"Invalid pot value: {self.pot!r}")
        if self.call_amount is None or self.call_amount < 0:
            errors.append(f"Invalid call_amount: {self.call_amount!r}")
        if self.my_money is not None and self.my_money < 0:
            errors.append(f"Negative my_money: {self.my_money!r}")

        non_empty_hand = [c for c in self.hand if c]
        if len(non_empty_hand) != 2 or len(self.valid_hand) != 2:
            errors.append(f"Hero hand must contain 2 valid cards for {self.mode.value}, got {self.hand!r}")

        if self.street == Street.INVALID:
            errors.append(f"Invalid community board state: {self.board!r}")

        all_cards = self.valid_hand + self.valid_board
        if len(set(all_cards)) != len(all_cards):
            errors.append(f"Duplicate card detected across hand+board: {all_cards!r}")

        # Contiguous board order check: e.g. flop1="", flop2="Kd", flop3="5d" is a partial read
        found_gap = False
        for slot_card in self.board:
            if not slot_card:
                found_gap = True
            elif found_gap:
                errors.append(f"Non-contiguous board card gap detected: {self.board!r}")
                break

        for c in non_empty_hand:
            if not is_valid_card_code(c, prof):
                errors.append(f"Card {c!r} not in {self.mode.value} deck")

        self.validation_errors = errors
        return errors

    @property
    def is_ready_for_decision(self) -> bool:
        return len(self.validate()) == 0

    @classmethod
    def from_v1_state(
        cls,
        state: PokerTableState,
        mode: GameMode = GameMode.CASH_5MAX,
    ) -> "RichTableState":
        """Upgrade a legacy `PokerTableState` into a `RichTableState`."""
        rich = cls(
            mode=mode,
            my_money=state.my_money,
            pot=state.pot,
            call_amount=state.call_amount,
            hand=list(state.hand),
            board=list(state.board),
            opponents=state.opponents,
            raw_ocr=dict(state.raw_ocr),
        )
        rich.validate()
        return rich

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "street": self.street.value,
            "hero_position": self.hero_position.value,
            "dealer_seat": self.dealer_seat,
            "players_behind": self.players_behind,
            "bank_balance": self.bank_balance,
            "total_wealth": self.total_wealth,
            "my_money": self.my_money,
            "pot": self.pot,
            "hero_eligible_pot": self.hero_eligible_pot,
            "call_amount": self.call_amount,
            "hero_street_bet": self.hero_street_bet,
            "inferred_bb": self.inferred_bb,
            "min_raise": self.min_raise,
            "effective_stack": self.effective_stack,
            "spr": round(self.spr, 3) if self.spr is not None else None,
            "pot_odds": round(self.pot_odds, 4) if self.pot_odds is not None else None,
            "hand": list(self.hand),
            "mini_hand": list(self.mini_hand),
            "hand_rank_label": self.hand_rank_label,
            "board": list(self.board),
            "opponents": self.opponents,
            "seats": [s.to_log_dict() for s in self.seats],
            "ocr_confidences": dict(self.ocr_confidences),
            "raw_ocr": dict(self.raw_ocr),
            "validation_errors": list(self.validation_errors),
        }
