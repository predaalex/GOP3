"""Multi-frame HandTracker state machine and persistent Bayesian OpponentHUDStore."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.logging_utils import LOGS_V2_DIR, PokerV2Logger
from gop3.games.poker.v2.state import (
    HERO_SEAT_ID,
    OpponentAction,
    RichTableState,
    Street,
)
from gop3.games.poker.v2.strategy_v2 import OpponentModelHint

DEFAULT_HUD_DB_PATH: Path = LOGS_V2_DIR / "opponents_db.json"


def normalize_player_key(raw_name: str) -> str:
    """Normalize noisy OCR player name into a stable dictionary key (empty if unreadable)."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", raw_name or "").lower()
    return cleaned if len(cleaned) >= 2 else ""


@dataclass
class OpponentProfile:
    """Cumulative observed statistics for a GOP3 opponent with Bayesian smoothing priors."""

    player_key: str
    display_name: str = ""
    last_title: str = ""
    hands_seen: int = 0
    vpip_hands: int = 0
    pfr_hands: int = 0
    all_in_hands: int = 0
    aggressive_actions: int = 0
    passive_actions: int = 0
    faced_hero_bet: int = 0
    folded_to_hero_bet: int = 0

    def smoothed_vpip(self, prior: float = 0.45, weight: float = 6.0) -> float:
        return (self.vpip_hands + weight * prior) / (self.hands_seen + weight)

    def smoothed_pfr(self, prior: float = 0.16, weight: float = 6.0) -> float:
        return (self.pfr_hands + weight * prior) / (self.hands_seen + weight)

    def smoothed_fold_to_bet(self, prior: float = 0.48, weight: float = 5.0) -> float:
        return (self.folded_to_hero_bet + weight * prior) / (self.faced_hero_bet + weight)

    @property
    def aggression_factor(self) -> float:
        return (self.aggressive_actions + 1.5) / (self.passive_actions + 1.5)

    def to_model_hint(self) -> OpponentModelHint:
        return OpponentModelHint(
            vpip=round(self.smoothed_vpip(), 4),
            pfr=round(self.smoothed_pfr(), 4),
            fold_to_bet=round(self.smoothed_fold_to_bet(), 4),
            aggression_factor=round(self.aggression_factor, 3),
        )


class OpponentHUDStore:
    """Persistent JSON-backed opponent tendency store with per-hand event deduplication."""

    def __init__(
        self,
        db_path: Optional[Path] = DEFAULT_HUD_DB_PATH,
        logger: Optional[PokerV2Logger] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else None
        self.logger = logger
        self.profiles: Dict[str, OpponentProfile] = {}
        self._seen_in_hand: Set[Tuple[int, str]] = set()
        self._vpip_in_hand: Set[Tuple[int, str]] = set()
        self._pfr_in_hand: Set[Tuple[int, str]] = set()
        self._allin_in_hand: Set[Tuple[int, str]] = set()
        self._action_logged: Set[Tuple[int, Street, str, OpponentAction]] = set()
        self._faced_bet_logged: Set[Tuple[int, Street, str]] = set()
        self.load()

    def load(self) -> None:
        if self.db_path is None or not self.db_path.is_file():
            return
        try:
            raw = json.loads(self.db_path.read_text(encoding="utf-8"))
            for key, item in raw.get("players", {}).items():
                self.profiles[key] = OpponentProfile(**item)
        except Exception as exc:
            if self.logger is not None:
                self.logger.warning(f"[HUD] Could not load opponent DB {self.db_path}: {exc}")

    def save(self) -> None:
        if self.db_path is None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"players": {k: asdict(p) for k, p in sorted(self.profiles.items())}}
        tmp = self.db_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.db_path)

    def get_or_create(self, raw_name: str, title: str = "") -> Optional[OpponentProfile]:
        key = normalize_player_key(raw_name)
        if not key:
            return None
        if key not in self.profiles:
            self.profiles[key] = OpponentProfile(player_key=key, display_name=raw_name.strip(), last_title=title)
        prof = self.profiles[key]
        if title:
            prof.last_title = title
        return prof

    def observe_table(
        self,
        hand_id: int,
        state: RichTableState,
        *,
        hero_raised_this_street: bool = False,
    ) -> Dict[int, OpponentModelHint]:
        """Update opponent stats from `state.seats` and return per-seat `OpponentModelHint`s."""
        hints: Dict[int, OpponentModelHint] = {}
        street = state.street

        for seat in state.seats:
            if not seat.is_occupied:
                continue
            prof = self.get_or_create(seat.name, title=seat.title)
            if prof is None:
                continue

            h_key = (hand_id, prof.player_key)
            if h_key not in self._seen_in_hand and (seat.has_cards or seat.last_action != OpponentAction.NONE):
                self._seen_in_hand.add(h_key)
                prof.hands_seen += 1

            act = seat.last_action
            if act in (OpponentAction.CALL, OpponentAction.RAISE, OpponentAction.ALL_IN):
                if h_key not in self._vpip_in_hand:
                    self._vpip_in_hand.add(h_key)
                    prof.vpip_hands += 1

            if street == Street.PREFLOP and act in (OpponentAction.RAISE, OpponentAction.ALL_IN):
                if h_key not in self._pfr_in_hand:
                    self._pfr_in_hand.add(h_key)
                    prof.pfr_hands += 1

            if act == OpponentAction.ALL_IN and h_key not in self._allin_in_hand:
                self._allin_in_hand.add(h_key)
                prof.all_in_hands += 1

            act_key = (hand_id, street, prof.player_key, act)
            if act_key not in self._action_logged:
                if act in (OpponentAction.RAISE, OpponentAction.ALL_IN):
                    self._action_logged.add(act_key)
                    prof.aggressive_actions += 1
                elif act == OpponentAction.CALL:
                    self._action_logged.add(act_key)
                    prof.passive_actions += 1

            fb_key = (hand_id, street, prof.player_key)
            if hero_raised_this_street and fb_key not in self._faced_bet_logged:
                if act == OpponentAction.FOLD or (not seat.has_cards and act != OpponentAction.ALL_IN):
                    self._faced_bet_logged.add(fb_key)
                    prof.faced_hero_bet += 1
                    prof.folded_to_hero_bet += 1
                elif act in (OpponentAction.CALL, OpponentAction.RAISE, OpponentAction.ALL_IN):
                    self._faced_bet_logged.add(fb_key)
                    prof.faced_hero_bet += 1

            hints[seat.seat_id] = prof.to_model_hint()

        return hints


@dataclass
class HandTracker:
    """Tracks multi-frame hand lifecycle, carries preflop BB across streets, and tracks betting initiative."""

    hud: Optional[OpponentHUDStore] = None
    logger: Optional[PokerV2Logger] = None
    hand_id: int = 0
    current_hole_cards: Tuple[str, ...] = ()
    current_street: Street = Street.PREFLOP
    current_dealer_seat: Optional[int] = None
    hand_big_blind: Optional[int] = None
    fixed_bb: Optional[int] = None
    table_bb: Optional[int] = None
    hand_start_stack: Optional[int] = None
    preflop_aggressor_seat: Optional[int] = None
    last_aggressor_seat: Optional[int] = None
    hero_raised_current_street: bool = False
    decisions_in_hand: int = 0

    def reset_table_context(self) -> None:
        """Reset per-table state when switching tables (preserving `fixed_bb`)."""
        self.current_hole_cards = ()
        self.current_dealer_seat = None
        self.hand_big_blind = None
        self.table_bb = None

    @property
    def hero_has_initiative(self) -> bool:
        return self.last_aggressor_seat == HERO_SEAT_ID

    def _is_new_hand(self, state: RichTableState) -> bool:
        if self.hand_id == 0:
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

    def update_on_turn(self, state: RichTableState) -> Dict[int, OpponentModelHint]:
        """Ingest a new turn's `RichTableState`, enrich `state.inferred_bb`, and return seat HUD hints."""
        if self._is_new_hand(state):
            prev_stack = self.hand_start_stack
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
            self.preflop_aggressor_seat = None
            self.last_aggressor_seat = None
            self.hero_raised_current_street = False
            self.decisions_in_hand = 0

            if self.logger is not None:
                delta_str = (
                    f"{(state.my_money - prev_stack):+d}"
                    if (prev_stack is not None and state.my_money is not None)
                    else "n/a"
                )
                self.logger.info(
                    f"=== [NEW HAND #{self.hand_id}] hand={state.hand} pos={state.hero_position.value} "
                    f"stack={state.my_money} (prev_delta={delta_str}) bb={self.hand_big_blind} ==="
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
                state.inferred_bb = self.hand_big_blind
            elif (self.fixed_bb or self.hand_big_blind or self.table_bb) is not None and state.street != Street.PREFLOP:
                eff_bb = self.fixed_bb or self.hand_big_blind or self.table_bb
                state.inferred_bb = eff_bb
                if state.call_amount == 0 and state.my_money is not None and eff_bb is not None:
                    state.min_raise = min(eff_bb, state.my_money)

        # Detect if an opponent took betting initiative
        for seat in state.active_seats:
            if seat.last_action in (OpponentAction.RAISE, OpponentAction.ALL_IN):
                self.last_aggressor_seat = seat.seat_id
                if state.street == Street.PREFLOP:
                    self.preflop_aggressor_seat = seat.seat_id

        hints: Dict[int, OpponentModelHint] = {}
        if self.hud is not None:
            hints = self.hud.observe_table(
                self.hand_id,
                state,
                hero_raised_this_street=self.hero_raised_current_street,
            )
            self.hud.save()
        return hints

    def record_hero_action(self, state: RichTableState, action: GameAction) -> None:
        """Update Hero initiative state right after Strategy v2 selects an action."""
        self.decisions_in_hand += 1
        if action.action in (PokerAction.RAISE, PokerAction.ALL_IN):
            self.last_aggressor_seat = HERO_SEAT_ID
            self.hero_raised_current_street = True
            if state.street == Street.PREFLOP:
                self.preflop_aggressor_seat = HERO_SEAT_ID
