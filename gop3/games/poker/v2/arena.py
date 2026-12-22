"""Headless 5-Max No-Limit Hold'em Cash Arena benchmarking Strategy v2 vs Strategy v1 (duplicate-deck bb/100)."""

from __future__ import annotations

import argparse
import io
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from phevaluator import evaluate_cards

from gop3.games.poker.action_executor import PokerAction, translate_strategy_to_game_action
from gop3.games.poker.strategy import conservative_continue_prob, decide_action_pro
from gop3.games.poker.v2.modes import GameMode, get_mode_profile
from gop3.games.poker.v2.ranges import starting_hand_top_pct
from gop3.games.poker.v2.state import (
    HERO_SEAT_ID,
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
    Street,
)
from gop3.games.poker.v2.strategy_v2 import PokerStrategyEngineV2
from gop3.games.poker.v2.telemetry import CLOCKWISE_SEAT_RING, resolve_hero_position_and_players_behind


@dataclass(frozen=True)
class ArchetypeBot:
    """Simulated GOP3 opponent archetype."""

    seat_id: int
    name: str
    title: str
    vpip_pct: float
    pfr_pct: float
    shove_pct: float
    postflop_stickiness: float  # 0.0 (fit-or-fold) .. 1.0 (sticky calling station)

    def decide_action(
        self,
        *,
        hand: Tuple[str, str],
        board: List[str],
        pot: int,
        call_amount: int,
        stack: int,
        bb: int,
        rng: np.random.Generator,
    ) -> Tuple[OpponentAction, int]:
        """Return `(action, additional_chips_put_in)`."""
        if stack <= 0:
            return OpponentAction.ALL_IN, 0

        top_pct = starting_hand_top_pct(hand[0], hand[1])
        to_call = min(call_amount, stack)

        if not board:
            # Preflop behavior (realistic GOP3 calling-station + short-stack emotional shover)
            is_short = stack <= bb * 15
            shove_prob = 0.65 if is_short else 0.55
            if top_pct <= self.shove_pct and rng.random() < shove_prob:
                return OpponentAction.ALL_IN, stack
            if top_pct <= self.pfr_pct and stack > to_call + bb:
                raise_add = min(stack - to_call, max(bb * 2, int((pot + to_call) * 0.75)))
                act = OpponentAction.ALL_IN if (to_call + raise_add >= stack) else OpponentAction.RAISE
                return act, to_call + raise_add
            if to_call == 0:
                return OpponentAction.CHECK, 0
            # Sensitivity to huge raises / all-ins (stations stick wider when short-stacked)
            call_bb = to_call / float(max(1, bb))
            if call_bb <= 3.5:
                eff_vpip = self.vpip_pct
            elif is_short:
                eff_vpip = max(
                    self.pfr_pct * 0.90,
                    self.vpip_pct * (0.45 + 0.45 * self.postflop_stickiness) * min(1.0, 6.0 / call_bb),
                )
            else:
                eff_vpip = max(self.pfr_pct * 0.85, self.vpip_pct * (2.8 / call_bb))
            if top_pct <= eff_vpip:
                act = OpponentAction.ALL_IN if to_call >= stack else OpponentAction.CALL
                return act, to_call
            return OpponentAction.FOLD, 0

        # Postflop behavior: evaluate current hand strength vs random sample quickly
        if len(board) < 5:
            # Quick rank heuristic + top_pct + pair/flush-draw check
            ranks = [c[0] for c in list(hand) + board]
            suits = [c[1] for c in list(hand) + board]
            has_pair_with_hole = (hand[0][0] == hand[1][0]) or (hand[0][0] in [c[0] for c in board]) or (hand[1][0] in [c[0] for c in board])
            has_trips_plus = any(ranks.count(r) >= 3 for r in set(ranks))
            has_fd = any(suits.count(s) >= 4 for s in set(suits))
            strength = (
                0.88 if has_trips_plus
                else (0.66 if (has_pair_with_hole and top_pct <= 25.0) else (0.50 if has_pair_with_hole else (0.45 if has_fd else 0.18)))
            )
        else:
            hero_rk = evaluate_cards(board[0], board[1], board[2], board[3], board[4], hand[0], hand[1])
            # phevaluator rank: 1 (Royal Flush) .. 7462 (7-high); < 3325 is Two Pair+, < 6185 is One Pair+
            strength = max(0.05, min(0.98, 1.0 - (hero_rk / 7462.0)))

        if to_call == 0:
            if strength >= 0.72 or (strength >= 0.45 and rng.random() < 0.25 * (1.0 + self.shove_pct / 20.0)):
                bet = min(stack, max(bb, int(pot * 0.60)))
                return (OpponentAction.ALL_IN if bet >= stack else OpponentAction.RAISE), bet
            return OpponentAction.CHECK, 0

        pot_odds = to_call / float(max(1, pot + to_call))
        call_thresh = max(0.18, pot_odds * (1.35 - 0.55 * self.postflop_stickiness))
        if strength >= 0.85 and stack > to_call + bb and rng.random() < 0.45:
            raise_add = min(stack - to_call, max(bb, int((pot + to_call) * 0.75)))
            return (OpponentAction.ALL_IN if to_call + raise_add >= stack else OpponentAction.RAISE), to_call + raise_add
        if strength >= call_thresh:
            return (OpponentAction.ALL_IN if to_call >= stack else OpponentAction.CALL), to_call
        return OpponentAction.FOLD, 0


DEFAULT_GOP3_ARCHETYPES: Tuple[ArchetypeBot, ...] = (
    ArchetypeBot(seat_id=0, name="CallingBob", title="VIP", vpip_pct=68.0, pfr_pct=10.0, shove_pct=4.0, postflop_stickiness=0.92),
    ArchetypeBot(seat_id=1, name="LimperDan", title="HIGH ROLLER", vpip_pct=58.0, pfr_pct=12.0, shove_pct=3.5, postflop_stickiness=0.72),
    ArchetypeBot(seat_id=2, name="ShoveMax", title="ON FIRE", vpip_pct=62.0, pfr_pct=30.0, shove_pct=22.0, postflop_stickiness=0.75),
    ArchetypeBot(seat_id=3, name="RegEva", title="SHARK", vpip_pct=26.0, pfr_pct=18.0, shove_pct=8.0, postflop_stickiness=0.40),
)


@dataclass
class ArenaBenchmarkResult:
    hands_played: int
    big_blind: int
    v1_net_chips: int
    v2_net_chips: int
    v1_bb_per_100: float
    v2_bb_per_100: float
    v2_edge_bb_per_100: float
    stack_bbs: int = 10
    rake_percent: float = 0.07


def _play_single_hand(
    *,
    engine_name: str,
    v2_engine: PokerStrategyEngineV2,
    deck_order: Sequence[str],
    dealer_seat: int,
    bb: int,
    starting_stack: int,
    bots: Dict[int, ArchetypeBot],
    hand_seed: int,
    rake_percent: float = 0.07,
) -> int:
    """Simulate one full 5-max NLHE hand on a GOP3 cash table (default 10 BB buy-in, 7% rake) and return Hero net chip delta."""
    rng = np.random.default_rng(hand_seed)
    sb = bb // 2

    # Deal 2 cards to each of the 5 seats in clockwise order from dealer
    d_idx = CLOCKWISE_SEAT_RING.index(dealer_seat)
    ring = list(CLOCKWISE_SEAT_RING[d_idx:] + CLOCKWISE_SEAT_RING[:d_idx])

    hands: Dict[int, Tuple[str, str]] = {}
    ptr = 0
    for sid in ring:
        hands[sid] = (deck_order[ptr], deck_order[ptr + 1])
        ptr += 2
    full_board = list(deck_order[ptr : ptr + 5])

    stacks: Dict[int, int] = {sid: starting_stack for sid in ring}
    total_invested: Dict[int, int] = {sid: 0 for sid in ring}
    folded: Dict[int, bool] = {sid: False for sid in ring}
    last_actions: Dict[int, OpponentAction] = {sid: OpponentAction.NONE for sid in ring}
    street_bets: Dict[int, int] = {sid: 0 for sid in ring}
    pot = 0

    # Post blinds: ring[1] = SB, ring[2] = BB
    sb_seat, bb_seat = ring[1], ring[2]
    for blind_seat, amt in ((sb_seat, sb), (bb_seat, bb)):
        put = min(stacks[blind_seat], amt)
        stacks[blind_seat] -= put
        total_invested[blind_seat] += put
        street_bets[blind_seat] = put
        pot += put

    hero_has_init = False

    for street_idx, board_len in enumerate((0, 3, 4, 5)):
        vis_board = full_board[:board_len] + [""] * (5 - board_len)
        if street_idx > 0:
            for sid in ring:
                street_bets[sid] = 0
                if not folded[sid] and stacks[sid] > 0:
                    last_actions[sid] = OpponentAction.NONE

        live_seats = [s for s in ring if not folded[s]]
        if len(live_seats) <= 1:
            break
        can_act_seats = [s for s in live_seats if stacks[s] > 0]
        if len(can_act_seats) <= 1 and len({street_bets[s] for s in live_seats if stacks[s] > 0}) <= 1:
            continue

        acting_order = (ring[3:] + ring[:3]) if street_idx == 0 else (ring[1:] + [ring[0]])
        current_high = max(street_bets.values())
        raises_this_street = 0
        need_to_act = {s for s in acting_order if not folded[s] and stacks[s] > 0}

        safety_steps = 0
        while need_to_act and safety_steps < 25:
            safety_steps += 1
            progressed = False
            for sid in acting_order:
                if sid not in need_to_act:
                    continue
                need_to_act.discard(sid)
                if folded[sid] or stacks[sid] <= 0:
                    continue
                if sum(1 for s in ring if not folded[s]) <= 1:
                    break

                progressed = True
                to_call = max(0, current_high - street_bets[sid])

                if sid == HERO_SEAT_ID:
                    active_opp_ids = [s for s in ring if s != HERO_SEAT_ID and not folded[s]]
                    all_in_opp_ids = [s for s in active_opp_ids if stacks[s] == 0]
                    street_enum = [Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER][street_idx]
                    h_pos, p_behind = resolve_hero_position_and_players_behind(
                        dealer_seat=dealer_seat,
                        occupied_seat_ids=[0, 1, 2, 3],
                        active_opponent_seat_ids=active_opp_ids,
                        all_in_opponent_seat_ids=all_in_opp_ids,
                        street=street_enum,
                    )

                    if engine_name == "v1":
                        # Exact v1 runner.py behavior (including min_raise=800, max_raise=40_000 & silence print)
                        with redirect_stdout(io.StringIO()):
                            r1 = decide_action_pro(
                                hand=list(hands[HERO_SEAT_ID]),
                                board=vis_board,
                                opponents=len(active_opp_ids),
                                pot_value=pot,
                                call_value=min(to_call, stacks[HERO_SEAT_ID]),
                                min_raise=800,
                                max_raise=40_000,
                                hero_stack=stacks[HERO_SEAT_ID],
                                opp_stack=None,
                                equity_samples=v2_engine.equity_samples,
                                continue_prob_fn=lambda r, n=len(active_opp_ids): conservative_continue_prob(r, n),
                            )
                        ga = translate_strategy_to_game_action(
                            strategy_result=r1,
                            call_value=min(to_call, stacks[HERO_SEAT_ID]),
                            pot_value=pot,
                            min_raise=800,
                            max_raise=max(0, stacks[HERO_SEAT_ID] - min(to_call, stacks[HERO_SEAT_ID])),
                            hero_stack=stacks[HERO_SEAT_ID],
                        )
                    else:
                        seat_objs = [
                            SeatTelemetry(
                                seat_id=osid,
                                is_occupied=True,
                                has_cards=not folded[osid],
                                is_dealer=(dealer_seat == osid),
                                stack=stacks[osid],
                                street_bet=street_bets[osid] if street_bets[osid] > 0 else None,
                                last_action=last_actions[osid],
                            )
                            for osid in (0, 1, 2, 3)
                        ]
                        rich = RichTableState(
                            mode=GameMode.CASH_5MAX,
                            my_money=stacks[HERO_SEAT_ID],
                            pot=pot,
                            call_amount=min(to_call, stacks[HERO_SEAT_ID]),
                            hand=list(hands[HERO_SEAT_ID]),
                            board=vis_board,
                            opponents=len(active_opp_ids),
                            hero_street_bet=street_bets[HERO_SEAT_ID] if street_bets[HERO_SEAT_ID] > 0 else None,
                            hero_is_dealer=(dealer_seat == HERO_SEAT_ID),
                            dealer_seat=dealer_seat,
                            hero_position=h_pos,
                            players_behind=p_behind,
                            inferred_bb=bb,
                            min_raise=max(bb, to_call),
                            seats=seat_objs,
                        )
                        ga = v2_engine.decide(rich, hero_has_initiative=hero_has_init).game_action

                    if ga.action == PokerAction.FOLD and to_call > 0:
                        folded[sid] = True
                        last_actions[sid] = OpponentAction.FOLD
                    elif ga.action in (PokerAction.CHECK, PokerAction.FOLD) and to_call == 0:
                        last_actions[sid] = OpponentAction.CHECK
                    elif ga.action == PokerAction.CALL or raises_this_street >= 3:
                        put = min(stacks[sid], to_call)
                        stacks[sid] -= put
                        total_invested[sid] += put
                        street_bets[sid] += put
                        pot += put
                        last_actions[sid] = OpponentAction.ALL_IN if stacks[sid] == 0 else OpponentAction.CALL
                    else:
                        # RAISE or ALL_IN
                        extra = stacks[sid] - min(stacks[sid], to_call) if ga.action == PokerAction.ALL_IN else ga.amount
                        put = min(stacks[sid], to_call + max(bb, extra))
                        stacks[sid] -= put
                        total_invested[sid] += put
                        street_bets[sid] += put
                        pot += put
                        hero_has_init = True
                        if street_bets[sid] > current_high:
                            current_high = street_bets[sid]
                            raises_this_street += 1
                            need_to_act = {
                                o for o in acting_order if o != sid and not folded[o] and stacks[o] > 0
                            }
                        last_actions[sid] = OpponentAction.ALL_IN if stacks[sid] == 0 else OpponentAction.RAISE
                else:
                    act, put_req = bots[sid].decide_action(
                        hand=hands[sid],
                        board=full_board[:board_len],
                        pot=pot,
                        call_amount=to_call,
                        stack=stacks[sid],
                        bb=bb,
                        rng=rng,
                    )
                    if act == OpponentAction.FOLD and to_call > 0:
                        folded[sid] = True
                        last_actions[sid] = OpponentAction.FOLD
                    elif act == OpponentAction.CHECK or (act == OpponentAction.FOLD and to_call == 0):
                        last_actions[sid] = OpponentAction.CHECK
                    elif act == OpponentAction.CALL or (raises_this_street >= 3 and put_req > to_call):
                        put = min(stacks[sid], to_call)
                        stacks[sid] -= put
                        total_invested[sid] += put
                        street_bets[sid] += put
                        pot += put
                        last_actions[sid] = OpponentAction.ALL_IN if stacks[sid] == 0 else OpponentAction.CALL
                    else:
                        put = min(stacks[sid], max(to_call, put_req))
                        stacks[sid] -= put
                        total_invested[sid] += put
                        street_bets[sid] += put
                        pot += put
                        if street_bets[sid] > current_high:
                            current_high = street_bets[sid]
                            raises_this_street += 1
                            hero_has_init = False
                            need_to_act = {
                                o for o in acting_order if o != sid and not folded[o] and stacks[o] > 0
                            }
                        last_actions[sid] = OpponentAction.ALL_IN if stacks[sid] == 0 else OpponentAction.RAISE
            if not progressed:
                break

    # Award main & side pots accurately by showdown hand strength (applying cash rake).
    rake_mult = max(0.0, 1.0 - max(0.0, float(rake_percent)))
    contenders = [s for s in ring if not folded[s]]
    if len(contenders) == 1:
        winnings = (pot * rake_mult) if contenders[0] == HERO_SEAT_ID else 0.0
        return int(round(stacks[HERO_SEAT_ID] + winnings - starting_stack))

    eval_ranks = {
        s: evaluate_cards(
            full_board[0], full_board[1], full_board[2], full_board[3], full_board[4], hands[s][0], hands[s][1]
        )
        for s in contenders
    }

    levels = sorted({total_invested[s] for s in ring if total_invested[s] > 0})
    prev = 0
    hero_payout = 0.0
    for lvl in levels:
        slice_amt = lvl - prev
        contributors = [s for s in ring if total_invested[s] >= lvl]
        layer_pot = slice_amt * len(contributors)
        eligible = [s for s in contributors if not folded[s]]
        if eligible and layer_pot > 0:
            net_layer = layer_pot * rake_mult
            best_rk = min(eval_ranks[s] for s in eligible)
            winners = [s for s in eligible if eval_ranks[s] == best_rk]
            if HERO_SEAT_ID in winners:
                hero_payout += net_layer / float(len(winners))
        prev = lvl

    return int(round(stacks[HERO_SEAT_ID] + hero_payout - starting_stack))


def run_duplicate_arena_benchmark(
    *,
    hands: int = 400,
    bb: int = 10_000,
    stack_bbs: int = 10,
    rake_percent: float = 0.07,
    equity_samples: int = 600,
    seed: int = 42,
) -> ArenaBenchmarkResult:
    """Run `hands` duplicate-deck 5-max Cash hands comparing Strategy v1 vs Strategy v2."""
    profile = get_mode_profile(GameMode.CASH_5MAX)
    base_deck = list(profile.deck)
    rng = np.random.default_rng(seed)
    bots = {b.seat_id: b for b in DEFAULT_GOP3_ARCHETYPES}
    v2_engine = PokerStrategyEngineV2(
        equity_samples=equity_samples,
        rake_percent=rake_percent,
        seed=seed,
    )

    v1_net = 0
    v2_net = 0
    start_stack = bb * stack_bbs

    for h_idx in range(hands):
        deck = list(base_deck)
        rng.shuffle(deck)
        dealer = CLOCKWISE_SEAT_RING[h_idx % len(CLOCKWISE_SEAT_RING)]
        h_seed = int(rng.integers(1, 1_000_000_000))

        v1_net += _play_single_hand(
            engine_name="v1",
            v2_engine=v2_engine,
            deck_order=deck,
            dealer_seat=dealer,
            bb=bb,
            starting_stack=start_stack,
            bots=bots,
            hand_seed=h_seed,
            rake_percent=rake_percent,
        )
        v2_net += _play_single_hand(
            engine_name="v2",
            v2_engine=v2_engine,
            deck_order=deck,
            dealer_seat=dealer,
            bb=bb,
            starting_stack=start_stack,
            bots=bots,
            hand_seed=h_seed,
            rake_percent=rake_percent,
        )

    scale = 100.0 / float(max(1, hands) * bb)
    v1_bb100 = v1_net * scale
    v2_bb100 = v2_net * scale
    return ArenaBenchmarkResult(
        hands_played=hands,
        big_blind=bb,
        v1_net_chips=v1_net,
        v2_net_chips=v2_net,
        v1_bb_per_100=round(v1_bb100, 2),
        v2_bb_per_100=round(v2_bb100, 2),
        v2_edge_bb_per_100=round(v2_bb100 - v1_bb100, 2),
        stack_bbs=stack_bbs,
        rake_percent=rake_percent,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless 5-Max Cash Poker Arena (Strategy v2 vs v1).")
    parser.add_argument("--hands", type=int, default=400, help="Number of duplicate-deck hands to simulate.")
    parser.add_argument("--bb", type=int, default=10_000, help="Big blind chip size (default 10,000 Saloon stakes).")
    parser.add_argument("--stack-bbs", type=int, default=10, help="Starting effective stack in BBs (default 10 for GOP3 10 BB buy-in).")
    parser.add_argument("--rake", type=float, default=0.07, help="Cash table rake fraction (default 0.07).")
    parser.add_argument("--samples", type=int, default=600, help="Equity MC samples per query inside arena.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible duplicate deals.")
    args = parser.parse_args()

    res = run_duplicate_arena_benchmark(
        hands=args.hands,
        bb=args.bb,
        stack_bbs=args.stack_bbs,
        rake_percent=args.rake,
        equity_samples=args.samples,
        seed=args.seed,
    )
    print(
        f"=== GOP3 5-Max Cash Arena ({res.hands_played} Duplicate Hands | "
        f"BB={res.big_blind:,} | Stack={res.stack_bbs} BB | Rake={res.rake_percent:.1%}) ==="
    )
    print(f"Strategy v1 (Baseline): {res.v1_net_chips:+,} chips  ({res.v1_bb_per_100:+.2f} bb/100)")
    print(f"Strategy v2 (New)     : {res.v2_net_chips:+,} chips  ({res.v2_bb_per_100:+.2f} bb/100)")
    print(f"Net v2 Improvement    : {res.v2_edge_bb_per_100:+.2f} bb/100")


if __name__ == "__main__":
    main()
