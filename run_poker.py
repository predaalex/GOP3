"""Entrypoint for the GOP3 Poker hand analyzer."""

import argparse

from gop3.games.poker.runner import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GOP3 Poker bot")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output from the poker extractor.",
    )
    parser.add_argument(
        "--save-examples",
        action="store_true",
        help="Auto-save every decision frame to errors/poker_examples/.",
    )
    args = parser.parse_args()
    run(debug=args.debug, save_examples=args.save_examples)
