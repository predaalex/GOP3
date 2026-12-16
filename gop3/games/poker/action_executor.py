"""Translate decide_action_pro EV output into concrete GOP3 UI actions.

GOP3 only exposes a small set of buttons:
    fold / check / call / raise (preset fractions of pot) / all-in

This module bridges the abstract EV engine (strategy.decide_action_pro) with
those concrete buttons. It computes legal raise sizes, picks the closest GOP3
preset to the EV-optimal raise, and returns a GameAction describing what to do.

The actual screen clicking is handled by the runner using left_click(), following
the same pattern as the Blackjack bot.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional


class PokerAction(Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    RAISE = "raise"
    ALL_IN = "all_in"


@dataclass
class GameAction:
    action: PokerAction
    amount: int = 0
    raise_to: int = 0
    description: str = ""
    raise_preset: Optional[str] = None


def clamp_int(value: int, lo: float, hi: float) -> int:
    return max(int(lo), min(value, int(hi)))


@dataclass
class RaiseOptions:
    """Concrete GOP3 raise presets derived from pot / call / stack."""

    half_pot: int
    three_quarter_pot: int
    pot_sized: int
    all_in: int
    min_raise: int
    max_raise: int


def compute_raise_options(
    pot_value: float,
    call_value: float,
    min_raise: float,
    max_raise: float,
    hero_stack: float,
) -> RaiseOptions:
    to_call = max(0.0, call_value)
    half_pot_raise = int(max(0.0, pot_value * 0.5))
    three_q_pot_raise = int(max(0.0, pot_value * 0.75))
    pot_raise = int(max(0.0, pot_value))
    all_in_raise = int(max(0.0, hero_stack - to_call))
    lo = max(0.0, float(min_raise))
    hi = max(0.0, float(max_raise))
    return RaiseOptions(
        half_pot=clamp_int(half_pot_raise, lo, hi),
        three_quarter_pot=clamp_int(three_q_pot_raise, lo, hi),
        pot_sized=clamp_int(pot_raise, lo, hi),
        all_in=clamp_int(all_in_raise, lo, hi),
        min_raise=int(lo),
        max_raise=int(hi),
    )


def pick_closest_raise(
    target_raise: int,
    opts: RaiseOptions,
    hero_stack: float,
    call_value: float,
) -> Optional[int]:
    candidates = [
        ("half_pot", opts.half_pot),
        ("three_quarter_pot", opts.three_quarter_pot),
        ("pot_sized", opts.pot_sized),
        ("all_in", opts.all_in),
    ]
    legal = [
        (name, amt)
        for name, amt in candidates
        if amt > 0 and opts.min_raise <= amt <= opts.max_raise
    ]
    if not legal:
        return None
    if target_raise >= opts.all_in and opts.all_in > 0:
        return opts.all_in
    best_name, best_amt = min(legal, key=lambda x: abs(x[1] - target_raise))
    return best_amt


def translate_strategy_to_game_action(
    strategy_result: Dict,
    call_value: float,
    pot_value: float,
    min_raise: float,
    max_raise: float,
    hero_stack: float,
    opp_stack: Optional[float] = None,
) -> GameAction:
    best_action = strategy_result.get("best_action", "fold")
    best_amount = strategy_result.get("amount", 0)
    ev_call = strategy_result.get("ev_call", 0.0)

    if best_action == "fold":
        return GameAction(
            PokerAction.FOLD,
            amount=0,
            raise_to=0,
            description=f"FOLD: best_ev={strategy_result.get('ev', 0.0):.0f} <= 0",
        )

    if call_value == 0 and best_action == "check":
        return GameAction(
            PokerAction.CHECK,
            amount=0,
            raise_to=0,
            description="CHECK: no bet facing us",
        )

    if call_value > 0:
        if best_action == "call":
            return GameAction(
                PokerAction.CALL,
                amount=int(call_value),
                raise_to=int(call_value),
                description=f"CALL {int(call_value)} (ev_call={ev_call:.0f})",
            )
        if best_action == "fold":
            return GameAction(
                PokerAction.FOLD,
                amount=0,
                raise_to=0,
                description=f"FOLD: call EV {ev_call:.0f} <= 0",
            )

    if best_action == "raise" or (call_value == 0 and best_action == "raise"):
        raise_options = compute_raise_options(
            pot_value=pot_value,
            call_value=call_value,
            min_raise=min_raise,
            max_raise=max_raise,
            hero_stack=hero_stack,
        )
        target_raise = int(best_amount)
        chosen_raise = pick_closest_raise(
            target_raise=target_raise,
            opts=raise_options,
            hero_stack=hero_stack,
            call_value=call_value,
        )
        if chosen_raise is None:
            if call_value > 0:
                return GameAction(
                    PokerAction.CALL,
                    amount=int(call_value),
                    raise_to=int(call_value),
                    description="FALLBACK CALL: no legal raise preset",
                )
            return GameAction(
                PokerAction.CHECK,
                amount=0,
                raise_to=0,
                description="FALLBACK CHECK: no legal raise preset",
            )
        total_commitment = call_value + chosen_raise
        # All-in if we commit the rest of our stack, or if the chosen raise
        # equals the (max_raise-clamped) all-in option.
        is_all_in = (
            total_commitment >= hero_stack - 1e-6
            or (chosen_raise == raise_options.all_in and raise_options.all_in > 0)
        )
        if is_all_in:
            return GameAction(
                PokerAction.ALL_IN,
                amount=int(hero_stack - call_value),
                raise_to=int(hero_stack),
                description=(
                    f"ALL-IN: raise {chosen_raise} (to {int(total_commitment)}) "
                    f"covers stack {int(hero_stack)}"
                ),
                raise_preset="all_in",
            )
        preset_name = _preset_name_for(chosen_raise, raise_options)
        return GameAction(
            PokerAction.RAISE,
            amount=chosen_raise,
            raise_to=int(total_commitment),
            description=f"RAISE {chosen_raise} (to {int(total_commitment)}) [{preset_name}]",
            raise_preset=preset_name,
        )

    if call_value > 0:
        return GameAction(
            PokerAction.CALL,
            amount=int(call_value),
            raise_to=int(call_value),
            description="SAFETY: default call",
        )
    return GameAction(
        PokerAction.CHECK,
        amount=0,
        raise_to=0,
        description="SAFETY: default check",
    )


def _preset_name_for(chosen_raise: int, opts: RaiseOptions) -> Optional[str]:
    if chosen_raise == opts.all_in and opts.all_in > 0:
        return "all_in"
    if chosen_raise == opts.pot_sized and opts.pot_sized > 0:
        return "pot"
    if chosen_raise == opts.three_quarter_pot and opts.three_quarter_pot > 0:
        return "three_quarter_pot"
    if chosen_raise == opts.half_pot and opts.half_pot > 0:
        return "half_pot"
    return None
