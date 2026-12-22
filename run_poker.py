"""Entrypoint for the GOP3 Poker hand analyzer & automated player (v1 & v2)."""

import argparse

from gop3.games.poker.runner import run as run_v1
from gop3.games.poker.v2.modes import GameMode
from gop3.games.poker.v2.runner_v2 import run_v2
from gop3.games.poker.v2.stocker import DEFAULT_STOCK_MULTIPLIER

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GOP3 Poker bot")
    parser.add_argument(
        "--engine",
        choices=["v1", "v2"],
        default="v2",
        help="Strategy/telemetry engine version (default: v2; use v1 for legacy baseline).",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in GameMode],
        default=GameMode.CASH_5MAX.value,
        help="GOP3 Poker table mode profile (default: cash_5max).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Shadow-mode (v2): run full OCR/telemetry/EV logging without clicking buttons.",
    )
    parser.add_argument(
        "--stock",
        action="store_true",
        help=f"Enable profit stocking (ON by default for v2): switch tables after FOLD when stack hits --stock-mult x buy-in (default {DEFAULT_STOCK_MULTIPLIER}x).",
    )
    parser.add_argument(
        "--no-stock",
        action="store_true",
        help="Disable automatic profit stocking table switching.",
    )
    parser.add_argument(
        "--stock-mult",
        type=float,
        default=None,
        help="Profit stocking multiplier (e.g. 2.0 for 40k->80k, 2.5 optimal default, 3.0 for 40k->120k). Setting this implies --stock.",
    )
    parser.add_argument(
        "--stock-buyin",
        type=int,
        default=None,
        help="Optional fixed buy-in chip baseline (e.g. 40000). Omit to auto-detect from Hand #1 total stack.",
    )
    parser.add_argument(
        "--bb",
        type=int,
        default=None,
        help="Optional fixed Big Blind chip amount (e.g. 800). Omit to auto-infer from preflop bet pills.",
    )
    parser.add_argument(
        "--stock-immediate",
        action="store_true",
        help="Switch tables immediately on target instead of waiting for the next 0-EV preflop FOLD.",
    )
    parser.add_argument(
        "--stop-loss-bi",
        type=float,
        default=15.0,
        help="Stop session gracefully if cumulative true-wealth loss reaches N buy-ins (default: 15.0; 0 to disable).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug console logging (session .log always records DEBUG).",
    )
    parser.add_argument(
        "--debug-turns",
        action="store_true",
        help="Auto-save F9-style fixture.png + annotated_preview.png + fixture.json (with decision) into logs/poker_v2/<date>/turns_<session>/ on every turn.",
    )
    parser.add_argument(
        "--save-examples",
        action="store_true",
        help="Auto-save every decision frame to errors/poker_examples/.",
    )
    args = parser.parse_args()
    stock_enabled = not args.no_stock
    stock_mult = args.stock_mult if args.stock_mult is not None else DEFAULT_STOCK_MULTIPLIER

    if args.engine == "v1":
        run_v1(debug=args.debug, save_examples=args.save_examples)
    else:
        run_v2(
            mode=args.mode,
            debug=args.debug,
            debug_turns=args.debug_turns,
            dry_run=args.dry_run,
            save_examples=args.save_examples,
            stock_enabled=stock_enabled,
            stock_multiplier=stock_mult,
            stock_buyin=args.stock_buyin,
            stock_immediate=args.stock_immediate,
            stop_loss_bi=args.stop_loss_bi,
            fixed_bb=args.bb,
        )
