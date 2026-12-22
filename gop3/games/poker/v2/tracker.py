"""Multi-frame HandTracker state machine with true total_wealth PnL, rake estimation, and session stop-loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.logging_utils import PokerV2Logger
from gop3.games.poker.v2.state import (
    HERO_SEAT_ID,
    OpponentAction,
    RichTableState,
    Street,
)


@dataclass
class HandTracker:
    """Tracks multi-frame hand lifecycle, true `total_wealth` PnL, BB carry-forward, and betting initiative."""

    logger: Optional[PokerV2Logger] = None
    hand_id: int = 0
    current_hole_cards: Tuple[str, ...] = ()
    current_street: Street = Street.PREFLOP
    current_dealer_seat: Optional[int] = None
    hand_big_blind: Optional[int] = None
    fixed_bb: Optional[int] = None
    table_bb: Optional[int] = None
    hand_start_stack: Optional[int] = None
    hand_start_wealth: Optional[int] = None
    hand_start_bb: Optional[int] = None
    session_start_wealth: Optional[int] = None
    last_seen_wealth: Optional[int] = None
    last_known_pot: Optional[int] = None
    last_hero_committed: int = 0
    last_hand_pnl: Optional[int] = None
    cumulative_pnl: int = 0
    completed_hands: int = 0
    completed_bb_sum: float = 0.0
    preflop_aggressor_seat: Optional[int] = None
    last_aggressor_seat: Optional[int] = None
    hero_raised_current_street: bool = False
    decisions_in_hand: int = 0
    _table_switched_pending: bool = False

    def reset_table_context(self) -> None:
        """Reset per-table state when switching tables (preserving `fixed_bb` and session PnL counters)."""
        self.current_hole_cards = ()
        self.current_dealer_seat = None
        self.hand_big_blind = None
        self.table_bb = None
        self._table_switched_pending = True

    @property
    def hero_has_initiative(self) -> bool:
        return self.last_aggressor_seat == HERO_SEAT_ID

    @property
    def session_bb_per_100(self) -> Optional[float]:
        """Rolling session win rate in big blinds per 100 completed hands."""
        if self.completed_hands <= 0:
            return None
        return (self.completed_bb_sum / float(self.completed_hands)) * 100.0

    def should_stop_loss(
        self,
        *,
        stop_loss_bi: float,
        buyin: Optional[int],
    ) -> Tuple[bool, str]:
        """Return `(True, reason)` if session losses hit or exceed `stop_loss_bi * buyin`."""
        if stop_loss_bi <= 0 or buyin is None or buyin <= 0:
            return False, ""
        loss_limit = -float(stop_loss_bi) * float(buyin)
        if self.cumulative_pnl <= loss_limit:
            return (
                True,
                f"cumulative_pnl={self.cumulative_pnl:+,} <= -{stop_loss_bi:g} BI ({loss_limit:,.0f})",
            )
        return False, ""

    def _is_new_hand(self, state: RichTableState) -> bool:
        if self.hand_id == 0 or self._table_switched_pending:
            return True
        valid_h = tuple(sorted(state.valid_hand))
        if len(valid_h) == 2 and self.current_hole_cards and valid_h != self.current_hole_cards:
            return True
        street_order = {Street.PREFLOP: 0, Street.FLOP: 1, Street.TURN: 2, Street.RIVER: 3, Street.INVALID: -1}
        if street_order[state.street] >= 0 and street_order[state.street] < street_order[self.current_street]:
            return True
        if (
            state.dealer_seat is not None
            and self.current_dealer_seat is not None
            and state.dealer_seat != self.current_dealer_seat
            and state.street == Street.PREFLOP
        ):
            return True
        return False

    def _finalize_previous_hand(self, current_wealth: Optional[int]) -> Optional[int]:
        """Compute true wealth PnL for the completed hand and emit a `hand_result` JSONL event."""
        prev_hand_id = self.hand_id
        prev_wealth = self.hand_start_wealth
        prev_pot = self.last_known_pot
        prev_bb = self.hand_start_bb or self.hand_big_blind or self.table_bb
        prev_committed = self.last_hero_committed

        if prev_hand_id <= 0 or prev_wealth is None or current_wealth is None:
            return None

        hand_pnl = int(current_wealth - prev_wealth)
        self.last_hand_pnl = hand_pnl
        self.cumulative_pnl += hand_pnl
        self.completed_hands += 1
        if prev_bb is not None and prev_bb > 0:
            self.completed_bb_sum += hand_pnl / float(prev_bb)

        est_rake: Optional[int] = None
        est_rake_pct: Optional[float] = None
        if hand_pnl > 0 and prev_pot is not None and prev_pot > 0:
            net_won_from_pot = hand_pnl + max(0, prev_committed)
            raw_rake = prev_pot - net_won_from_pot
            if 0 <= raw_rake <= int(prev_pot * 0.25):
                est_rake = int(raw_rake)
                est_rake_pct = round(raw_rake / float(prev_pot), 4)

        if self.logger is not None:
            bb100 = self.session_bb_per_100
            self.logger.write_jsonl(
                "hand_result",
                {
                    "hand_id": prev_hand_id,
                    "prev_wealth": prev_wealth,
                    "current_wealth": current_wealth,
                    "hand_pnl": hand_pnl,
                    "cumulative_pnl": self.cumulative_pnl,
                    "completed_hands": self.completed_hands,
                    "session_bb_per_100": round(bb100, 2) if bb100 is not None else None,
                    "bb": prev_bb,
                    "last_known_pot": prev_pot,
                    "hero_committed_est": prev_committed,
                    "est_rake": est_rake,
                    "est_rake_pct": est_rake_pct,
                },
            )
        return hand_pnl

    def update_on_turn(self, state: RichTableState) -> None:
        """Ingest a new turn's `RichTableState`, enrich `state.inferred_bb`, and update session wealth PnL."""
        current_wealth = state.total_wealth
        if self.session_start_wealth is None and current_wealth is not None:
            self.session_start_wealth = current_wealth

        if self._is_new_hand(state):
            prev_stack = self.hand_start_stack
            hand_pnl = self._finalize_previous_hand(current_wealth)
            self._table_switched_pending = False

            self.hand_id += 1
            self.current_hole_cards = tuple(sorted(state.valid_hand)) if len(state.valid_hand) == 2 else ()
            self.current_street = state.street
            self.current_dealer_seat = state.dealer_seat
            if self.fixed_bb is not None and self.fixed_bb > 0:
                self.table_bb = self.fixed_bb
                self.hand_big_blind = self.fixed_bb
                state.inferred_bb = self.fixed_bb
            elif state.street == Street.PREFLOP and state.inferred_bb:
                if state.profile.reloadable_chips:
                    self.table_bb = (
                        min(self.table_bb, state.inferred_bb)
                        if self.table_bb is not None
                        else state.inferred_bb
                    )
                else:
                    self.table_bb = state.inferred_bb
                self.hand_big_blind = self.table_bb
                state.inferred_bb = self.hand_big_blind
            else:
                self.hand_big_blind = self.table_bb
                if self.hand_big_blind is not None:
                    state.inferred_bb = self.hand_big_blind
            self.hand_start_stack = state.my_money
            self.hand_start_wealth = current_wealth
            self.hand_start_bb = self.hand_big_blind
            self.last_known_pot = state.pot
            self.last_hero_committed = max(0, state.hero_street_bet or 0)
            self.preflop_aggressor_seat = None
            self.last_aggressor_seat = None
            self.hero_raised_current_street = False
            self.decisions_in_hand = 0

            if self.logger is not None:
                if hand_pnl is not None:
                    delta_str = f"{hand_pnl:+d}"
                elif prev_stack is not None and state.my_money is not None:
                    delta_str = f"{(state.my_money - prev_stack):+d}"
                else:
                    delta_str = "n/a"
                bb100_str = (
                    f"{self.session_bb_per_100:+.1f}" if self.session_bb_per_100 is not None else "n/a"
                )
                self.logger.info(
                    f"=== [NEW HAND #{self.hand_id}] hand={state.hand} pos={state.hero_position.value} "
                    f"stack={state.my_money} wealth={current_wealth} (prev_delta={delta_str}, "
                    f"cum_pnl={self.cumulative_pnl:+d}, bb/100={bb100_str}) bb={self.hand_big_blind} ==="
                )
        else:
            if state.street != self.current_street and state.street != Street.INVALID:
                self.current_street = state.street
                self.hero_raised_current_street = False

            # Keep Cash 5-Max table_bb refined downward if a smaller valid BB is read preflop;
            # carry confirmed BB forward onto Flop / Turn / River!
            if (
                state.street == Street.PREFLOP
                and self.fixed_bb is None
                and state.inferred_bb
                and state.profile.reloadable_chips
            ):
                self.table_bb = (
                    min(self.table_bb, state.inferred_bb)
                    if self.table_bb is not None
                    else state.inferred_bb
                )
                self.hand_big_blind = self.table_bb
                self.hand_start_bb = self.table_bb
                state.inferred_bb = self.hand_big_blind
            elif (self.fixed_bb or self.hand_big_blind or self.table_bb) is not None and state.street != Street.PREFLOP:
                eff_bb = self.fixed_bb or self.hand_big_blind or self.table_bb
                state.inferred_bb = eff_bb
                if state.call_amount == 0 and state.my_money is not None and eff_bb is not None:
                    state.min_raise = min(eff_bb, state.my_money)

            if state.pot is not None:
                self.last_known_pot = state.pot
            if self.hand_start_stack is not None and state.my_money is not None:
                spent_so_far = max(0, self.hand_start_stack - state.my_money)
                self.last_hero_committed = max(self.last_hero_committed, spent_so_far)

        if current_wealth is not None:
            self.last_seen_wealth = current_wealth

        # Detect if an opponent took betting initiative
        for seat in state.active_seats:
            if seat.last_action in (OpponentAction.RAISE, OpponentAction.ALL_IN):
                self.last_aggressor_seat = seat.seat_id
                if state.street == Street.PREFLOP:
                    self.preflop_aggressor_seat = seat.seat_id

    def record_hero_action(self, state: RichTableState, action: GameAction) -> None:
        """Update Hero initiative state and committed-chip estimate right after Strategy v2 selects an action."""
        self.decisions_in_hand += 1
        extra_put = 0
        if action.action == PokerAction.CALL:
            extra_put = max(0, int(action.amount or state.call_amount or 0))
        elif action.action in (PokerAction.RAISE, PokerAction.ALL_IN):
            extra_put = max(0, int(action.amount or 0))
            self.last_aggressor_seat = HERO_SEAT_ID
            self.hero_raised_current_street = True
            if state.street == Street.PREFLOP:
                self.preflop_aggressor_seat = HERO_SEAT_ID
        if extra_put > 0:
            self.last_hero_committed += extra_put
            if state.pot is not None:
                self.last_known_pot = state.pot + extra_put
