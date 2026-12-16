"""Poker EV calculation and action decision engine."""

from __future__ import annotations

import math
from functools import lru_cache
from math import comb
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from gop3.games.poker import simulation as default_simulation


def compute_ev(
    pot_value: Optional[float],
    call_value: Optional[float],
    win_prob: Optional[float],
    lose_prob: Optional[float],
) -> Optional[float]:
    """Compute basic EV of calling given pot before action and call amount."""
    if None in (pot_value, call_value, win_prob, lose_prob):
        return None
    pot_if_call = pot_value + call_value
    return (win_prob * pot_if_call) - (lose_prob * call_value)


def sigmoid(x: float) -> float:
    """Logistic sigmoid helper."""
    return 1.0 / (1.0 + math.exp(-x))


def binom_pmf(n: int, k: int, p: float) -> float:
    """Binomial probability mass function P(X = k) for n trials with prob p."""
    if k < 0 or k > n:
        return 0.0
    if p <= 0:
        return 1.0 if k == 0 else 0.0
    if p >= 1:
        return 1.0 if k == n else 0.0
    return comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


def clamp(x: float, lo: float, hi: float) -> float:
    """Clamp x to [lo, hi]."""
    return max(lo, min(hi, x))


def logistic_continue_prob(R: float) -> float:
    """Default per-opponent continue probability vs raise size R."""
    a, b = -0.2, -0.0002
    return sigmoid(a + b * float(R))


def conservative_continue_prob(R: float, opponents: int) -> float:
    """Per-opponent continue probability with a multiway floor."""
    a, b = -0.2, -0.0002
    base = sigmoid(a + b * float(R))
    p_floor = min(0.18 + 0.03 * max(0, opponents - 1), 0.32)
    return max(base, p_floor)


def decide_action_pro(
    hand: Sequence[str],
    board: Sequence[str],
    opponents: int,
    pot_value: float,
    call_value: float,
    min_raise: float = 0,
    max_raise: float = 0,
    hero_stack: Optional[float] = None,
    opp_stack: Optional[float] = None,
    get_equity: Optional[Callable[[int], Tuple[float, float]]] = None,
    equity_samples: int = 20000,
    continue_prob_fn: Callable[[float], float] = logistic_continue_prob,
    rake_percent: float = 0.0,
    rake_cap: Optional[float] = None,
    simulation_module: Any = None,
) -> Dict[str, Any]:
    """Evaluate fold/check/call/raise options and return the highest-EV action."""
    opponents = max(0, int(opponents))
    hero_stack_val = float("inf") if hero_stack is None else float(max(0, hero_stack))
    opp_stack_val = float("inf") if opp_stack is None else float(max(0, opp_stack))

    max_affordable_raise = max(0.0, hero_stack_val - call_value)
    max_raise = 0.0 if max_raise <= 0 else min(float(max_raise), max_affordable_raise)
    min_raise = max(0.0, float(min_raise))

    if call_value == 0:
        max_raise = min(max_raise, float(pot_value), 4.0 * max(1.0, min_raise))

    if get_equity is None:
        sim = simulation_module or default_simulation

        @lru_cache(None)
        def _equity(k: int) -> Tuple[float, float]:
            if k <= 0:
                return (1.0, 0.0)
            win, lose, tie = sim.monte_carlo(
                hand, board, opponents=k, samples=equity_samples
            )
            print(f"Simulation: {[win, lose, tie]}")
            return (win, tie)

        get_equity = _equity
    else:
        get_equity = lru_cache(None)(get_equity)

    def apply_rake(pot_total: float) -> float:
        if rake_percent <= 0:
            return 0.0
        rake = pot_total * rake_percent
        if rake_cap is not None:
            rake = min(rake, rake_cap)
        return rake

    def ev_call_option() -> float:
        k = max(1, opponents)
        win, tie = get_equity(k)
        lose = max(0.0, 1.0 - win - tie)
        if call_value == 0:
            pot_sd = pot_value
            rake = apply_rake(pot_sd)
            return win * (pot_sd - rake) + tie * 0.5 * (pot_sd - rake)
        pot_sd = pot_value + call_value
        rake = apply_rake(pot_sd)
        return win * (pot_sd - rake) + tie * 0.5 * (pot_sd - rake) - lose * call_value

    def ev_raise_option(R: float, p_cont_override: Optional[float] = None) -> float:
        R = clamp(R, 0.0, max_raise)
        if R <= 0:
            return float("-inf")
        p_cont = clamp(
            p_cont_override if p_cont_override is not None else continue_prob_fn(R),
            0.0,
            1.0,
        )

        ev = 0.0
        for k in range(0, opponents + 1):
            pk = binom_pmf(opponents, k, p_cont)
            if pk == 0.0:
                continue
            if k == 0:
                ev += pk * pot_value
                continue

            hero_invest = clamp(call_value + R, 0.0, hero_stack_val)
            caller_each = clamp(R, 0.0, opp_stack_val)
            pot_sd = pot_value + hero_invest + k * caller_each
            rake = apply_rake(pot_sd)

            win, tie = get_equity(k)
            lose = max(0.0, 1.0 - win - tie)
            ev_k = win * (pot_sd - rake) + tie * 0.5 * (pot_sd - rake) - lose * hero_invest
            ev += pk * ev_k
        return ev

    out_details: Dict[str, float] = {}
    ev_call = ev_call_option()
    out_details["call" if call_value > 0 else "check"] = ev_call

    best_action = "check" if call_value == 0 else "call"
    best_amount = 0
    best_ev = ev_call

    allow_raises = True
    if call_value == 0 and opponents >= 3:
        equity_gate = 1.0 / (opponents + 1.5)
        win_gate, _ = get_equity(max(1, opponents))
        if win_gate < equity_gate:
            allow_raises = False

    if allow_raises and min_raise > 0 and max_raise >= min_raise:
        R = min_raise
        seen = set()
        while R <= max_raise + 1e-9:
            Rr = round(R)
            if Rr not in seen:
                p_cont = conservative_continue_prob(Rr, opponents)
                evR = ev_raise_option(Rr, p_cont_override=p_cont)
                out_details[f"raise_{Rr}"] = evR
                if evR > best_ev:
                    best_action, best_amount, best_ev = ("raise", Rr, evR)
                seen.add(Rr)
            R += min_raise

    if call_value > 0 and best_ev <= 0.0:
        return {
            "best_action": "fold",
            "amount": 0,
            "ev": 0.0,
            "ev_call": ev_call,
            "details": out_details,
        }

    return {
        "best_action": best_action,
        "amount": best_amount,
        "ev": best_ev,
        "ev_call": ev_call,
        "details": out_details,
    }
