"""GOP3 Poker Strategy v2 — Pot-normalized EV, conditional range narrowing, position/SPR realization, and preset optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from math import comb
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.board_texture import BoardAnalysis, HandRole, analyze_board_and_hand
from gop3.games.poker.v2.equity import (
    EquityEstimate,
    compute_layered_side_pot_ev,
    estimate_range_equity,
)
from gop3.games.poker.v2.logging_utils import PokerV2Logger
from gop3.games.poker.v2.modes import GameMode, ModeProfile
from gop3.games.poker.v2.ranges import (
    HERO_3BET_TOP_PCT,
    HERO_RFI_TOP_PCT,
    SHORT_STACK_CALL_SHOVE_TOP_PCT,
    SHORT_STACK_OPEN_TOP_PCT,
    SHORT_STACK_PUSH_TOP_PCT,
    HandRange,
    WeightedComboRange,
    build_opponent_range,
    canonicalize_starting_hand,
    filter_range_for_board_action,
    is_short_stack_mode,
    short_stack_top_pct,
    starting_hand_top_pct,
)
from gop3.games.poker.v2.state import (
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
    Street,
)


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _binom_pmf(n: int, k: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))


@dataclass
class StrategyDecisionV2:
    """Complete explainable Strategy v2 decision output."""

    game_action: GameAction
    best_ev: float
    ev_check_or_call: float
    preset_evs: Dict[str, float]
    raw_equity: EquityEstimate
    realization_factor: float
    realized_equity: float
    board_analysis: BoardAnalysis
    opponent_range_descriptions: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_v1_dict(self) -> Dict[str, Any]:
        """Compatibility view matching legacy `decide_action_pro` dict schema."""
        act = self.game_action.action.value
        if act == "all_in":
            act = "raise" if self.game_action.amount > 0 else "call"
        return {
            "best_action": act,
            "amount": self.game_action.amount,
            "ev": self.best_ev,
            "ev_call": self.ev_check_or_call,
            "details": dict(self.preset_evs),
        }

    def to_log_summary(self, state: RichTableState) -> Dict[str, Any]:
        return {
            "mode": state.mode.value,
            "street": state.street.value,
            "position": state.hero_position.value,
            "players_behind": state.players_behind,
            "hand": list(state.valid_hand),
            "canonical_hand": (
                canonicalize_starting_hand(state.valid_hand[0], state.valid_hand[1])
                if len(state.valid_hand) == 2
                else ""
            ),
            "board": list(state.valid_board),
            "hand_role": self.board_analysis.hero_role.value,
            "board_wetness": self.board_analysis.wetness,
            "opponents": state.opponents,
            "pot": state.pot,
            "call_amount": state.call_amount,
            "my_money": state.my_money,
            "effective_stack": state.effective_stack,
            "inferred_bb": state.inferred_bb,
            "spr": round(state.spr, 3) if state.spr is not None else None,
            "equity_win": round(self.raw_equity.win_prob, 4),
            "equity_tie_share": round(self.raw_equity.tie_share, 4),
            "equity_total": round(self.raw_equity.total_equity, 4),
            "equity_method": self.raw_equity.method,
            "realization_factor": round(self.realization_factor, 3),
            "realized_equity": round(self.realized_equity, 4),
            "action": self.game_action.action.value,
            "amount": self.game_action.amount,
            "raise_to": self.game_action.raise_to,
            "preset": self.game_action.raise_preset,
            "ev": round(self.best_ev, 2),
            "ev_check_or_call": round(self.ev_check_or_call, 2),
            "preset_evs": {k: round(v, 2) for k, v in self.preset_evs.items()},
            "opponent_ranges": list(self.opponent_range_descriptions),
            "notes": list(self.notes),
        }


def compute_pot_relative_continue_prob(
    *,
    raise_extra: float,
    pot_after_call: float,
    foldable_opponents: int,
    profile: ModeProfile,
    board_wetness: float,
    facing_aggression: bool,
    avg_fold_to_bet_hint: Optional[float] = None,
) -> float:
    """Scale-invariant per-opponent continue probability parameterized by pot fraction `r = R / pot_after_call`."""
    r = max(0.0, float(raise_extra)) / max(1.0, float(pot_after_call))
    # Logarithmic pot-ratio decay: realistic sensitivity from 0.25x pot to 3x pot overbet shoves
    # GOP3 stations stick wider on wet/dynamic boards chasing draws and weak pairs.
    alpha = profile.base_fold_alpha + 0.35 * (board_wetness - 0.35) + (0.28 if facing_aggression else 0.0)
    if avg_fold_to_bet_hint is not None:
        # Higher observed fold-to-bet shifts continue probability down
        alpha -= (avg_fold_to_bet_hint - 0.50) * 0.90

    logit = alpha - profile.base_fold_beta * math.log1p(1.8 * r)
    base = _sigmoid(logit)

    floor = min(
        profile.multiway_floor_base
        + profile.multiway_floor_step * max(0, foldable_opponents - 1)
        + 0.06 * board_wetness
        + (0.06 if facing_aggression else 0.0),
        profile.multiway_floor_cap + (0.08 if facing_aggression else 0.0),
    )
    # Tiny-bet / pot-odds reality floor: GOP3 players rarely fold when getting huge pot odds
    # (e.g. r=0.08 min-bet into 2.5M pot gives 13.5:1 -> ~93%+ continue, NOT 48%).
    if r <= 0.25:
        tiny_bet_floor = 1.0 - 0.85 * (r / (1.0 + r))
        floor = max(floor, tiny_bet_floor)

    # GOP3 calling-station overbet decay (> 1.15x pot): softer decay with a realistic call floor
    # because recreational GOP3 opponents routinely call off short-stack jams.
    if r > 1.15:
        overbet_decay = 1.0 / (1.0 + 0.35 * ((r - 1.15) ** 1.10))
        base *= overbet_decay
        floor = max(0.22, floor * max(0.75, overbet_decay))

    return _clamp(max(base, floor), 0.22, 0.96)


def compute_equity_realization_factor(
    state: RichTableState,
    board_info: BoardAnalysis,
    *,
    is_all_in_commitment: bool,
) -> float:
    """Estimate fraction of raw showdown equity Hero actually realizes across remaining streets (`R_eq`)."""
    street = state.street
    if street == Street.RIVER or is_all_in_commitment:
        return 1.00

    spr = state.spr if state.spr is not None else 4.0
    if spr <= 0.35:
        return 0.98

    r_eq = 1.00
    streets_rem = street.streets_remaining  # 3 preflop, 2 flop, 1 turn

    # 1) Positional realization adjustment
    if state.players_behind == 0 or state.hero_position == Position.BTN:
        r_eq += 0.03 * streets_rem
    elif state.hero_position in (Position.SB, Position.BB):
        r_eq -= 0.04 * streets_rem
    elif state.players_behind >= 2:
        r_eq -= 0.025 * streets_rem

    # 2) Multiway realization penalty on non-nutted hands
    if state.opponents >= 2 and board_info.hero_role not in (HandRole.NUT_VALUE, HandRole.STRONG_VALUE, HandRole.COMBO_DRAW):
        r_eq -= 0.035 * (state.opponents - 1)

    # 3) Street & hand-playability / implied-odds adjustment
    h0, h1 = state.valid_hand[0], state.valid_hand[1]
    if street == Street.PREFLOP:
        eff_stack_chips = state.effective_stack if state.effective_stack is not None else (state.my_money or 0)
        eff_bb = (
            (eff_stack_chips + max(0, state.hero_street_bet or 0)) / float(max(1, state.inferred_bb))
            if state.inferred_bb is not None
            else None
        )
        short_stack = is_short_stack_mode(eff_bb, 15.0)
        is_suited = h0[1] == h1[1]
        is_pair = h0[0] == h1[0]
        gap = abs(
            "23456789TJQKA".index(h0[0]) - "23456789TJQKA".index(h1[0])
        )
        if short_stack:
            # At 10-15 BB, implied odds vanish: skip set-mining & suited-connector bonuses
            # and penalize low speculative hands / dominated offsuit junk that bleed to rake.
            ss_pct = short_stack_top_pct(h0, h1)
            if not is_pair and ss_pct > 45.0:
                r_eq -= 0.16
            elif not is_pair and not is_suited and ss_pct > 30.0:
                r_eq -= 0.08
            elif is_suited and ss_pct <= 24.0:
                r_eq += 0.02
        else:
            top_pct = starting_hand_top_pct(h0, h1)
            if is_pair and spr >= 4.0 and top_pct <= 60.0:
                r_eq += 0.05  # Set-mining implied odds
            if is_suited:
                r_eq += 0.04
            if not is_pair and gap <= 2 and top_pct <= 55.0:
                r_eq += 0.03
            # Dominated offsuit rag hands (e.g. Q2o, K3o, J4o, 97o) suffer severe reverse implied odds
            if not is_suited and not is_pair and top_pct > 48.0:
                r_eq -= 0.16
            elif top_pct > 65.0:
                r_eq -= 0.12
    else:
        role = board_info.hero_role
        if role == HandRole.NUT_VALUE:
            r_eq += 0.10 if spr >= 1.5 else 0.04
        elif role == HandRole.STRONG_VALUE:
            r_eq += 0.05
        elif role == HandRole.COMBO_DRAW:
            r_eq += 0.08 if spr >= 2.0 else 0.02
        elif role == HandRole.STRONG_DRAW:
            r_eq += (0.07 if board_info.hero_nut_flush_draw else 0.04) if spr >= 2.5 else 0.0
        elif role in (HandRole.BLUFF_CATCHER, HandRole.AIR) and streets_rem >= 2:
            r_eq -= 0.08

    return _clamp(r_eq, 0.52, 1.18)


def _build_active_opponent_ranges_and_caps(
    state: RichTableState,
    *,
    short_stack_preflop: bool = False,
) -> Tuple[List[Union[HandRange, WeightedComboRange]], List[float], int, bool]:
    """Derive per-opponent `(range, max_additional_chips_callable)` plus count of already-all-in villains."""
    profile = state.profile
    bb = float(max(1, state.inferred_bb or 800))
    call_val = float(max(0, state.call_amount or 0))
    hero_bet = float(max(0, state.hero_street_bet or 0))
    facing_total_bb = (call_val + hero_bet) / bb
    elig_pot = float(state.hero_eligible_pot if state.hero_eligible_pot is not None else (state.pot or 0))
    is_postflop = state.street != Street.PREFLOP and len(state.valid_board) >= 3

    active = state.active_seats
    opp_count = max(1, state.opponents) if state.opponents > 0 else max(1, len(active))

    ranges: List[Union[HandRange, WeightedComboRange]] = []
    extra_caps: List[float] = []  # How much EXTRA beyond current street call each opponent can match
    unfoldable_all_in_count = 0
    facing_aggression = call_val > bb * 1.25 if state.street == Street.PREFLOP else call_val > 0

    def _make_postflop_prior(act: OpponentAction) -> HandRange:
        # Avoid shrinking postflop prior to 7% JJ+ just because a postflop bet exceeds 10 BBs;
        # let `filter_range_for_board_action` perform board-connected narrowing instead.
        if act in (OpponentAction.RAISE, OpponentAction.ALL_IN):
            return HandRange.top_percent(48.0, profile=profile, min_floor_weight=0.05)
        if act == OpponentAction.CALL:
            return HandRange.top_percent(56.0, profile=profile, min_floor_weight=0.06)
        if act == OpponentAction.CHECK:
            return HandRange.top_percent(68.0, profile=profile, min_floor_weight=0.10)
        return HandRange.top_percent(65.0, profile=profile, min_floor_weight=0.12)

    if active:
        for seat in active:
            seat_bet = float(seat.street_bet or 0)
            bet_bb = max(facing_total_bb if seat.last_action in (OpponentAction.RAISE, OpponentAction.ALL_IN) else 1.0, seat_bet / bb)
            stack_bb = ((seat.stack + seat_bet) / bb) if seat.stack is not None else None

            eff_action = seat.last_action
            if eff_action == OpponentAction.NONE and call_val > bb * 1.5 and len(active) == 1:
                eff_action = OpponentAction.RAISE
            if eff_action in (OpponentAction.RAISE, OpponentAction.ALL_IN):
                facing_aggression = True

            raw_pot = float(state.pot or 0)
            if is_postflop:
                # Ignore impossible single-seat OCR bet spikes (> raw_pot) when computing bet-to-pot ratio
                eff_seat_bet = seat_bet if (raw_pot <= 0 or seat_bet <= raw_pot) else 0.0
                pot_before_bet = max(bb, elig_pot - eff_seat_bet)
                bet_to_pot = (eff_seat_bet / pot_before_bet) if eff_seat_bet > 0 else (1.0 if eff_action == OpponentAction.ALL_IN else 0.0)
                prior = _make_postflop_prior(eff_action)
                rng: Union[HandRange, WeightedComboRange] = filter_range_for_board_action(
                    prior,
                    state.valid_board,
                    eff_action,
                    bet_to_pot,
                    state.street,
                    profile=profile,
                )
            elif short_stack_preflop and eff_action in (OpponentAction.ALL_IN, OpponentAction.RAISE):
                # Short-stack villains shove/raise pairs + Ax + Kx high cards rather than low connectors
                pct = 22.0 if (eff_action == OpponentAction.ALL_IN and (stack_bb is None or stack_bb <= 12.0)) else max(9.0, min(28.0, 22.0 - max(0.0, bet_bb - 2.5) * 1.2))
                rng = HandRange.top_percent(pct, profile=profile, min_floor_weight=0.003, short_stack_order=True)
            else:
                rng = build_opponent_range(
                    action=eff_action,
                    bet_to_bb=bet_bb,
                    opp_stack_bb=stack_bb,
                    profile=profile,
                )
            ranges.append(rng)

            if seat.last_action == OpponentAction.ALL_IN or seat.stack == 0:
                unfoldable_all_in_count += 1
                extra_caps.append(0.0)
            elif seat.stack is not None:
                # Amount this opponent still has behind to call a raise above the current street price
                extra_caps.append(float(max(0, seat.stack)))
            else:
                extra_caps.append(float(state.my_money or 1_000_000_000))
    else:
        # Fallback when constructed from v1 state without per-seat telemetry
        inferred_act = (
            OpponentAction.RAISE
            if (state.street == Street.PREFLOP and facing_total_bb >= 2.2) or (state.street != Street.PREFLOP and call_val > 0)
            else OpponentAction.CALL
        )
        for idx in range(opp_count):
            # First opponent represents the aggressor if facing a bet; others are callers/yet-to-act
            act = inferred_act if idx == 0 else OpponentAction.CALL
            if is_postflop:
                pot_before_bet = max(bb, elig_pot - call_val)
                b2p = (call_val / pot_before_bet) if (idx == 0 and call_val > 0) else 0.0
                ranges.append(
                    filter_range_for_board_action(
                        _make_postflop_prior(act),
                        state.valid_board,
                        act,
                        b2p,
                        state.street,
                        profile=profile,
                    )
                )
            else:
                ranges.append(
                    build_opponent_range(
                        action=act,
                        bet_to_bb=max(1.0, facing_total_bb),
                        profile=profile,
                    )
                )
            extra_caps.append(float(state.my_money or 1_000_000_000))

    return ranges, extra_caps, unfoldable_all_in_count, facing_aggression


def _enumerate_gop3_raise_presets(
    *,
    pot: int,
    call_amount: int,
    min_raise: int,
    hero_stack: int,
    max_opp_extra_cap: float,
    allow_all_in: bool = True,
    short_stack_preflop: bool = False,
    facing_raise: bool = False,
    is_postflop: bool = False,
    hero_role: Optional[HandRole] = None,
    board_wetness: float = 0.0,
) -> List[Tuple[str, int]]:
    """Return deduplicated `(preset_name, extra_raise_R)` options corresponding to actual GOP3 UI buttons."""
    max_hero_extra = max(0, hero_stack - call_amount)
    if max_hero_extra <= 0 or max_opp_extra_cap <= 0:
        return []

    # Effective maximum raise that can actually be contested by at least one opponent (or commits Hero all-in)
    all_in_extra = max_hero_extra
    lo = max(1, min(min_raise if min_raise > 0 else 1, all_in_extra))
    pot_after_call = max(1, pot + call_amount)

    if short_stack_preflop:
        if facing_raise:
            # At 10-15 BB facing a raise/open, reshove cleanly all-in instead of awkward mini 3-bets
            return [("all_in", all_in_extra)] if allow_all_in else []
        # Opening or iso-raising limpers at 10-15 BB: tight linear value open (2-2.5 BB) or clean jam;
        # skip bloated 3.5 BB pot opens that pot-commit Hero without push/fold clarity.
        raw_candidates: List[Tuple[str, int]] = [
            ("min_raise", lo),
            ("half_pot", int(round(0.50 * pot_after_call))),
        ]
        if allow_all_in:
            raw_candidates.append(("all_in", all_in_extra))
    else:
        raw_candidates = [
            ("min_raise", lo),
            ("half_pot", int(round(0.50 * pot_after_call))),
            ("three_quarter_pot", int(round(0.75 * pot_after_call))),
            ("pot", int(round(1.00 * pot_after_call))),
        ]
        # Geometric sizing discipline: only include direct ALL-IN shove when allowed and SPR <= 2.5
        if allow_all_in and all_in_extra <= int(round(2.50 * pot_after_call)):
            raw_candidates.append(("all_in", all_in_extra))

        # Punish GOP3 calling stations with larger value sizing (3/4 pot / pot) on postflop value hands
        if is_postflop and call_amount == 0 and hero_role in (HandRole.NUT_VALUE, HandRole.STRONG_VALUE):
            non_min = [(n, a) for n, a in raw_candidates if n != "min_raise"]
            if non_min:
                raw_candidates = non_min
            if board_wetness >= 0.40:
                wet_value = [(n, a) for n, a in raw_candidates if n != "half_pot"]
                if wet_value:
                    raw_candidates = wet_value

    dedup: List[Tuple[str, int]] = []
    seen_amounts = set()
    # Prefer named GOP3 drawer preset labels when two amounts collide (e.g. all_in == half_pot)
    priority_order = [name for name, _ in [("all_in", 0), ("half_pot", 0), ("three_quarter_pot", 0), ("pot", 0), ("min_raise", 0)] if name in dict(raw_candidates)]
    by_name = dict(raw_candidates)

    for name in priority_order:
        amt = by_name[name]
        clamped = max(lo, min(amt, all_in_extra))
        if clamped <= 0:
            continue
        if not allow_all_in and clamped >= all_in_extra:
            continue
        # Skip presets way above deepest opponent's remaining stack unless that preset is the smallest legal one
        if clamped > max_opp_extra_cap * 1.25 and any(a >= max_opp_extra_cap for _, a in dedup):
            continue
        if clamped not in seen_amounts:
            seen_amounts.add(clamped)
            dedup.append((name, clamped))

    dedup.sort(key=lambda pair: pair[1])
    return dedup


class PokerStrategyEngineV2:
    """Mode-aware, range-weighted, pot-normalized EV optimizer for GOP3 5-Max Poker."""

    def __init__(
        self,
        *,
        equity_samples: int = 6_000,
        rake_percent: Optional[float] = None,
        rake_cap: Optional[float] = None,
        hero_has_initiative: bool = False,
        logger: Optional[PokerV2Logger] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.equity_samples = equity_samples
        self.rake_percent = rake_percent
        self.rake_cap = rake_cap
        self.hero_has_initiative = hero_has_initiative
        self.logger = logger
        self.seed = seed

    def decide(
        self,
        state: RichTableState,
        *,
        hero_has_initiative: Optional[bool] = None,
    ) -> StrategyDecisionV2:
        """Compute optimal GOP3 `GameAction` with full preset EV table and diagnostic breakdown."""
        errors = state.validate()
        if errors:
            raise ValueError(f"Cannot run Strategy v2 on invalid RichTableState: {errors}")

        profile = state.profile
        rake_percent = profile.rake_percent if self.rake_percent is None else self.rake_percent
        rake_cap = profile.rake_cap if self.rake_cap is None else self.rake_cap
        pot = int(state.pot or 0)
        eligible_pot = int(state.hero_eligible_pot if state.hero_eligible_pot is not None else pot)
        call_val = int(state.call_amount or 0)
        hero_stack = int(state.my_money if state.my_money is not None else max(pot * 4, call_val + 10_000))
        effective_call = min(call_val, hero_stack)
        bb = int(max(1, state.inferred_bb or 800))
        min_raise = int(state.min_raise if state.min_raise is not None else max(bb, effective_call))
        has_init = self.hero_has_initiative if hero_has_initiative is None else hero_has_initiative

        eff_stack_chips = state.effective_stack if state.effective_stack is not None else hero_stack
        effective_stack_bb = (
            (eff_stack_chips + max(0, state.hero_street_bet or 0)) / float(bb)
            if state.inferred_bb is not None
            else None
        )
        short_stack_preflop = state.street == Street.PREFLOP and is_short_stack_mode(effective_stack_bb, 15.0)
        call_bb = effective_call / float(bb)

        board_info = analyze_board_and_hand(state.valid_hand, state.valid_board)
        opp_ranges, opp_extra_caps, unfoldable_all_ins, facing_aggression = _build_active_opponent_ranges_and_caps(
            state,
            short_stack_preflop=short_stack_preflop,
        )
        n_opps = len(opp_ranges)
        foldable_opps = max(0, n_opps - unfoldable_all_ins)

        # 1) Baseline range-weighted equity against all currently active opponents
        base_equity = estimate_range_equity(
            state.valid_hand,
            state.valid_board,
            opp_ranges,
            samples=self.equity_samples,
            profile=profile,
            seed=self.seed,
        )

        is_call_all_in = effective_call >= hero_stack or (
            opp_extra_caps and max(opp_extra_caps) <= 0
        )
        r_eq = compute_equity_realization_factor(
            state,
            board_info,
            is_all_in_commitment=is_call_all_in,
        )
        realized_eq = _clamp(base_equity.total_equity * r_eq, 0.0, 0.995)

        notes: List[str] = []
        preset_evs: Dict[str, float] = {}

        def _apply_rake(total_pot: float) -> float:
            if rake_percent <= 0:
                return total_pot
            rk = total_pot * rake_percent
            if rake_cap is not None:
                rk = min(rk, rake_cap)
            return max(0.0, total_pot - rk)

        # 2) EV of CHECK (call_val == 0) or CALL (call_val > 0) using hero-eligible main pot
        if effective_call == 0:
            ev_passive = realized_eq * _apply_rake(float(eligible_pot))
            preset_evs["check"] = ev_passive
        else:
            preset_evs["fold"] = 0.0
            pot_if_call = float(eligible_pot + effective_call)
            ev_passive = realized_eq * _apply_rake(pot_if_call) - float(effective_call)
            # ICM survival risk penalty in non-reloadable tournament modes when risking large chunk of stack
            if profile.icm_risk_aversion > 0 and hero_stack > 0:
                stack_risk_frac = effective_call / float(hero_stack)
                ev_passive -= profile.icm_risk_aversion * stack_risk_frac * (1.0 - realized_eq) * float(effective_call)
            preset_evs["call"] = ev_passive

        # 3) Preflop & Multiway Raise Gating (prevents spewing into limped multiway pots or reopening with air)
        allow_raises = True
        top_pct = starting_hand_top_pct(state.valid_hand[0], state.valid_hand[1])

        if state.street == Street.PREFLOP:
            if short_stack_preflop:
                ss_pct = short_stack_top_pct(state.valid_hand[0], state.valid_hand[1])
                notes.append(f"short_stack_preflop_mode: eff={effective_stack_bb:.1f}bb ss_pct={ss_pct:.1f}%")
                is_push_depth = effective_stack_bb is not None and effective_stack_bb <= 12.0
                open_chart = SHORT_STACK_PUSH_TOP_PCT if is_push_depth else SHORT_STACK_OPEN_TOP_PCT
                ss_open_cap = open_chart.get(state.hero_position, 12.0)
                ss_call_shove_cap = SHORT_STACK_CALL_SHOVE_TOP_PCT.get(state.hero_position, 9.5)

                if effective_call == 0:
                    iso_threshold = max(7.0, ss_open_cap - 2.0 * max(0, n_opps - 1))
                    if ss_pct > iso_threshold:
                        allow_raises = False
                        notes.append(f"short_stack_check_discipline: ss_pct={ss_pct:.1f}% > open_cap={iso_threshold:.1f}%")
                elif call_bb >= 2.2:
                    # Facing an open-raise or shove at 10-15 BB: only reshove strong domination pairs/Ax/Kx
                    reshove_cap = max(5.5, ss_call_shove_cap - 1.5 * max(0, n_opps - 1))
                    if ss_pct > reshove_cap:
                        allow_raises = False
                        notes.append(f"short_stack_reshove_gate: ss_pct={ss_pct:.1f}% > cap={reshove_cap:.1f}%")
                else:
                    iso_threshold = max(8.0, ss_open_cap - 2.0 * max(0, n_opps - 1))
                    if ss_pct > iso_threshold:
                        allow_raises = False
                        notes.append(f"short_stack_limp_gate: ss_pct={ss_pct:.1f}% > open_cap={iso_threshold:.1f}%")
            else:
                rfi_cap = HERO_RFI_TOP_PCT.get(state.hero_position, 23.0)
                three_bet_cap = HERO_3BET_TOP_PCT.get(state.hero_position, 7.5)
                if effective_call == 0:
                    # Checking option in BB / SB vs limpers: only iso-raise strong hands tightened per extra opponent
                    iso_threshold = max(8.0, rfi_cap - 4.0 * max(0, n_opps - 1))
                    if top_pct > iso_threshold:
                        allow_raises = False
                        notes.append(f"preflop_check_discipline: top_pct={top_pct:.1f}% > iso_cap={iso_threshold:.1f}%")
                else:
                    if call_bb >= 2.2:
                        # Facing an open-raise or 3-bet: only 3-bet/4-bet premium value (plus occasional suited wheel Ace bluff HU)
                        can_3bet = top_pct <= three_bet_cap * (1.25 if n_opps == 1 else 0.90)
                        if not can_3bet:
                            allow_raises = False
                            notes.append(f"preflop_3bet_gate: top_pct={top_pct:.1f}% > 3bet_cap={three_bet_cap:.1f}%")
                    else:
                        # Facing 1 BB limp(s): only raise hands inside positional RFI/iso chart
                        iso_threshold = max(10.0, rfi_cap - 3.0 * max(0, n_opps - 1))
                        if top_pct > iso_threshold:
                            allow_raises = False
                            notes.append(f"preflop_limp_gate: top_pct={top_pct:.1f}% > rfi_cap={iso_threshold:.1f}%")
        else:
            # Postflop pot-control & multiway/station bluff gate
            role = board_info.hero_role
            if role == HandRole.WEAK_DRAW:
                # Weak gutshots check/call rather than bloating the pot or barreling turn/river into stations
                if effective_call > 0 or n_opps >= 2 or state.street != Street.FLOP or realized_eq < 0.28:
                    allow_raises = False
                    notes.append(f"postflop_pot_control: role={role.value} street={state.street.value} opps={n_opps}")
            elif role == HandRole.BLUFF_CATCHER:
                # Bluff-catchers check/call rather than bloating pots or bluffing river into calling stations
                if effective_call > 0 or n_opps >= 2 or state.street == Street.RIVER:
                    allow_raises = False
                    notes.append(f"postflop_pot_control: role={role.value} opps={n_opps}")
            elif role == HandRole.AIR:
                # Only allow pure c-bet bluffs on a dry HU flop with genuine preflop initiative (never turn/river barrels)
                if not (
                    state.street == Street.FLOP
                    and effective_call == 0
                    and n_opps == 1
                    and board_info.wetness <= 0.35
                    and has_init
                ):
                    allow_raises = False
                    notes.append("postflop_no_spew_bluff: air blocked outside dry HU flop c-bet")
            elif role == HandRole.MEDIUM_SHOWDOWN and effective_call > 0:
                # Facing a bet with medium single-pair showdown value -> call/fold rather than turning hand into a bluff
                allow_raises = False
                notes.append("postflop_medium_sd_facing_bet: block raise")

        # 4) Evaluate exact clickable GOP3 raise presets using Conditional Range Narrowing & Side-Pot caps
        if state.street == Street.PREFLOP:
            allow_all_in = True
        else:
            allow_all_in = (
                board_info.hero_role in (HandRole.NUT_VALUE, HandRole.STRONG_VALUE, HandRole.COMBO_DRAW)
                or (board_info.hero_role == HandRole.STRONG_DRAW and realized_eq >= 0.48)
            )
            if not allow_all_in:
                notes.append(f"postflop_no_shove_gate: role={board_info.hero_role.value} eq={realized_eq:.2f}")

        max_opp_extra = max(opp_extra_caps) if opp_extra_caps else 0.0
        presets = (
            _enumerate_gop3_raise_presets(
                pot=eligible_pot,
                call_amount=effective_call,
                min_raise=min_raise,
                hero_stack=hero_stack,
                max_opp_extra_cap=max_opp_extra,
                allow_all_in=allow_all_in,
                short_stack_preflop=short_stack_preflop,
                facing_raise=(call_bb >= 2.2),
                is_postflop=(state.street != Street.PREFLOP),
                hero_role=board_info.hero_role,
                board_wetness=board_info.wetness,
            )
            if allow_raises
            else []
        )

        # Cache conditional equity queries `(num_callers, quantized_slice_pct)` to avoid redundant simulations
        cond_eq_cache: Dict[Tuple[int, int], float] = {}

        def _conditional_equity(total_contesting: int, keep_frac: float) -> float:
            q_pct = max(3, min(100, int(round(keep_frac * 100.0)) if keep_frac < 0.15 else int(round(keep_frac * 20.0)) * 5))
            key = (total_contesting, q_pct)
            if key not in cond_eq_cache:
                sliced_ranges = [
                    opp_ranges[i].slice_top_fraction(q_pct / 100.0)
                    for i in range(min(total_contesting, len(opp_ranges)))
                ]
                est = estimate_range_equity(
                    state.valid_hand,
                    state.valid_board,
                    sliced_ranges,
                    samples=max(2_000, self.equity_samples // 2),
                    profile=profile,
                    seed=(self.seed + q_pct + total_contesting) if self.seed is not None else None,
                )
                cond_eq_cache[key] = est.total_equity
            return cond_eq_cache[key]

        pot_after_call = float(eligible_pot + effective_call)
        best_raise_name: Optional[str] = None
        best_raise_extra: int = 0
        best_raise_ev: float = float("-inf")

        # Separate already-all-in caps (0.0 extra) from foldable opponent extra caps
        foldable_caps = sorted([c for c in opp_extra_caps if c > 0], reverse=True)

        for preset_name, R in presets:
            p_cont = compute_pot_relative_continue_prob(
                raise_extra=float(R),
                pot_after_call=pot_after_call,
                foldable_opponents=max(1, foldable_opps),
                profile=profile,
                board_wetness=board_info.wetness,
                facing_aggression=facing_aggression,
            )
            # Narrow villain's continuing range as bet size increases (Adverse Selection / Equity-When-Called!)
            # Massive overbets (>1.25x pot) isolate only the very top of villain's range (sets/two-pair+/monsters).
            r_pot = float(R) / max(1.0, pot_after_call)
            overbet_tightener = 1.0 / (1.0 + 0.65 * max(0.0, r_pot - 1.15))
            keep_frac = _clamp(p_cont * 1.15 * overbet_tightener, 0.03, 1.0)

            ev_preset = 0.0
            for k_foldable_callers in range(0, foldable_opps + 1):
                pk = _binom_pmf(foldable_opps, k_foldable_callers, p_cont)
                if pk <= 1e-9:
                    continue

                total_contesting = unfoldable_all_ins + k_foldable_callers
                if total_contesting == 0:
                    # Everyone folded and nobody was already all-in -> win pot uncontested!
                    ev_preset += pk * float(eligible_pot)
                    continue

                # Realization adjustment for post-raise play when stacks remain deep
                raise_is_all_in = (effective_call + R) >= hero_stack or R >= max_opp_extra
                post_raise_realization = 1.0 if raise_is_all_in else _clamp(0.92 + 0.08 * r_eq, 0.80, 1.05)

                # Before Hero acts: `eligible_pot` is in the middle. Hero puts `effective_call` to match current bet (contested by all `total_contesting`),
                # PLUS `R` extra (matched only by the `k_foldable_callers` up to their `foldable_caps`!).
                main_pot_with_call = float(eligible_pot + effective_call)
                if k_foldable_callers == 0:
                    # Foldable opponents folded; only already-all-in villains contest `main_pot_with_call`, and Hero's extra `R` is returned uncalled!
                    eq_allin = _conditional_equity(unfoldable_all_ins, 1.0)
                    ev_k = eq_allin * _apply_rake(main_pot_with_call) - float(effective_call)
                else:
                    matched_extras = [
                        min(float(R), foldable_caps[min(ci, len(foldable_caps) - 1)] if foldable_caps else float(R))
                        for ci in range(k_foldable_callers)
                    ]
                    max_matched_R = max(matched_extras)
                    if unfoldable_all_ins > 0:
                        # Main pot contested by (unfoldable_all_ins + k_foldable_callers), side pot contested only by k_foldable_callers!
                        eq_main = _clamp(_conditional_equity(total_contesting, keep_frac) * post_raise_realization, 0.0, 0.995)
                        side_ev = compute_layered_side_pot_ev(
                            pot_before=0.0,
                            hero_invest=max_matched_R,
                            caller_max_invests=matched_extras,
                            equity_by_Active_count=lambda m, kf=keep_frac, pr=post_raise_realization: _clamp(
                                _conditional_equity(m, kf) * pr, 0.0, 0.995
                            ),
                            rake_percent=rake_percent,
                            rake_cap=rake_cap,
                        )
                        ev_k = (eq_main * _apply_rake(main_pot_with_call) - float(effective_call)) + side_ev
                    else:
                        ev_k = compute_layered_side_pot_ev(
                            pot_before=main_pot_with_call,
                            hero_invest=max_matched_R,
                            caller_max_invests=matched_extras,
                            equity_by_Active_count=lambda m, kf=keep_frac, pr=post_raise_realization: _clamp(
                                _conditional_equity(m, kf) * pr, 0.0, 0.995
                            ),
                            rake_percent=rake_percent,
                            rake_cap=rake_cap,
                        ) - float(effective_call)

                ev_preset += pk * ev_k

            # Re-raise / blowback risk penalty when reopening action with non-nutted hand and deep stack behind
            remaining_behind = max(0, hero_stack - effective_call - R)
            if (
                remaining_behind > bb * 2
                and foldable_opps > 0
                and board_info.hero_role not in (HandRole.NUT_VALUE, HandRole.STRONG_VALUE, HandRole.COMBO_DRAW)
            ):
                blowback_prob = min(0.30, 0.07 * max(1, state.players_behind + (1 if facing_aggression else 0)))
                ev_preset -= blowback_prob * 0.35 * float(R)

            if profile.icm_risk_aversion > 0 and hero_stack > 0:
                risk_frac = min(1.0, (effective_call + R) / float(hero_stack))
                ev_preset -= profile.icm_risk_aversion * risk_frac * 0.25 * float(effective_call + R)

            preset_evs[preset_name] = ev_preset
            if ev_preset > best_raise_ev:
                best_raise_ev = ev_preset
                best_raise_name = preset_name
                best_raise_extra = R

        # 5) Final Action Selection with Minimum EV-Edge Guardrail
        min_edge = profile.min_ev_edge_bb * float(bb)
        chosen_action: GameAction

        if best_raise_name is not None and best_raise_ev > max(ev_passive + min_edge, min_edge if effective_call > 0 else 0.0):
            total_to = effective_call + best_raise_extra
            is_shove = total_to >= hero_stack or best_raise_name == "all_in"
            if is_shove:
                chosen_action = GameAction(
                    action=PokerAction.ALL_IN,
                    amount=best_raise_extra,
                    raise_to=total_to,
                    description=f"ALL-IN +{best_raise_extra} (to {total_to}) | EV={best_raise_ev:.0f}",
                    raise_preset="all_in",
                )
            else:
                chosen_action = GameAction(
                    action=PokerAction.RAISE,
                    amount=best_raise_extra,
                    raise_to=total_to,
                    description=f"RAISE +{best_raise_extra} (to {total_to}) [{best_raise_name}] | EV={best_raise_ev:.0f}",
                    raise_preset=best_raise_name,
                )
            best_ev = best_raise_ev
        elif effective_call == 0:
            chosen_action = GameAction(
                action=PokerAction.CHECK,
                amount=0,
                raise_to=0,
                description=f"CHECK | EV={ev_passive:.0f}",
            )
            best_ev = ev_passive
        else:
            # Facing a bet: require positive realized EV (above small Cash edge threshold) to call!
            if ev_passive > min_edge * 0.5:
                is_call_shove = effective_call >= hero_stack
                chosen_action = GameAction(
                    action=PokerAction.CALL,
                    amount=effective_call,
                    raise_to=effective_call,
                    description=(
                        f"CALL {'ALL-IN ' if is_call_shove else ''}{effective_call} | EV={ev_passive:.0f} "
                        f"(eq={realized_eq:.1%}, odds={state.pot_odds or 0.0:.1%})"
                    ),
                )
                best_ev = ev_passive
            else:
                chosen_action = GameAction(
                    action=PokerAction.FOLD,
                    amount=0,
                    raise_to=0,
                    description=(
                        f"FOLD vs {effective_call} | call_EV={ev_passive:.0f} <= 0 "
                        f"(eq={realized_eq:.1%} < odds={state.pot_odds or 0.0:.1%})"
                    ),
                )
                best_ev = 0.0

        decision = StrategyDecisionV2(
            game_action=chosen_action,
            best_ev=best_ev,
            ev_check_or_call=ev_passive,
            preset_evs=preset_evs,
            raw_equity=base_equity,
            realization_factor=r_eq,
            realized_equity=realized_eq,
            board_analysis=board_info,
            opponent_range_descriptions=[r.description for r in opp_ranges],
            notes=notes,
        )

        if self.logger is not None:
            self.logger.log_strategy_decision(decision.to_log_summary(state))

        return decision
