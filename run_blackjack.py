"""Entrypoint for the GOP3 Blackjack bot."""

import argparse

from gop3.games.blackjack.runner import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GOP3 Blackjack bot")
    parser.add_argument(
        "--save-examples",
        action="store_true",
        help="Auto-save every decision frame to errors/blackjack_examples/",
    )
    args = parser.parse_args()
    run(save_examples=args.save_examples)
