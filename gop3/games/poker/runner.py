"""Live Poker hand analyzer loop.

Automatically plays GOP3 poker by detecting when it is the player's turn
(fold button visible on screen) and executing the highest-EV action.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2 as cv

from gop3.config import AppConfig
from gop3.core.capture import find_game_window, grab_window_bgr
from gop3.core.errors import ErrorRecorder
from gop3.games.poker import simulation
from gop3.games.poker.extractor import PokerTableExtractor
from gop3.games.poker.strategy import conservative_continue_prob, decide_action_pro
from gop3.core.input import left_click, move_to_window_corner
from gop3.core.ocr import format_chip_amount
from gop3.games.poker.action_executor import translate_strategy_to_game_action

LOOP_SLEEP_SECONDS = 0.3


def run(config: AppConfig | None = None, debug: bool = False) -> None:
    """Attach to the GOP3 window and play poker automatically.

    Scans for the fold button each loop iteration. When it is visible,
    it is the player's turn — extract table state, compute the best EV
    action, and execute it on screen.
    """
    cfg = config or AppConfig()
    game_window = find_game_window(title=cfg.window_title, size=cfg.window_size)
    extractor = PokerTableExtractor(
        layout=cfg.poker,
        error_recorder=ErrorRecorder(),
        debug=debug,
    )

    print("Poker bot started. Scanning for your turn...")

    while True:
        game_image = grab_window_bgr(game_window)

        # Detect "my turn" by checking if the fold button is visible.
        fold_point = extractor.find_fold_button(game_image)
        if fold_point is None:
            # Not our turn — wait and poll again.
            time.sleep(LOOP_SLEEP_SECONDS)
            continue

        # --- It's our turn. Extract table state. ---
        state = extractor.extract_state(game_image)
        print(f"\n=== My turn ===")
        print(f"Number of opponents: {state.opponents}")
        print(f"Player Cards: {state.hand[0]}-{state.hand[1]}")
        print(f"Flop1 cards: {state.board[0]}")
        print(f"Flop2 cards: {state.board[1]}")
        print(f"Flop3 cards: {state.board[2]}")
        print(f"Turn cards: {state.board[3]}")
        print(f"River cards: {state.board[4]}")

        my_money = state.my_money if state.my_money is not None else 5000
        print(f"My money: {format_chip_amount(my_money)}")
        print(f"Pot value: {format_chip_amount(state.pot)}")
        print(f"Call Value: {format_chip_amount(state.call_amount)}")

        if state.pot is None or state.call_amount is None:
            print("Skipping EV decision because pot or call failed to parse (error saved).")
            time.sleep(LOOP_SLEEP_SECONDS)
            continue

        result = decide_action_pro(
            hand=state.hand,
            board=state.board,
            opponents=state.opponents,
            pot_value=state.pot,
            call_value=state.call_amount,
            min_raise=800,
            max_raise=40_000,
            hero_stack=my_money,
            opp_stack=None,
            simulation_module=simulation,
            equity_samples=50000,
            continue_prob_fn=lambda r: conservative_continue_prob(r, state.opponents),
        )

        print(f"EV(call/check) = {format_chip_amount(result['ev_call'])}")
        if result["best_action"] == "raise":
            print(f"Best: RAISE {result['amount']} | EV = {format_chip_amount(result['ev'])}")
        else:
            print(f"Best: {result['best_action'].upper()} | EV = {format_chip_amount(result['ev'])}")

        # --- Translate strategy result to concrete GOP3 UI action ---
        call_value = state.call_amount or 0
        min_raise = 800                      # table minimum raise increment
        max_raise = max(0, my_money - call_value)   # everything left in your stack

        game_action = translate_strategy_to_game_action(
            strategy_result=result,
            call_value=call_value,
            pot_value=state.pot or 0,
            min_raise=min_raise,
            max_raise=max_raise,
            hero_stack=my_money,
            opp_stack=None,
        )

        print(f"Action: {game_action.action.value.upper()} | {game_action.description}")

        # --- Execute the action on screen via template matching ---
        # Simplified flow: bet and raise buttons do the same thing,
        # so try both and click whichever is visible.
        game_image = grab_window_bgr(game_window)
        action_val = game_action.action.value
        preset = game_action.raise_preset

        def _click(button_name: str, finder) -> bool:
            """Find a button, log result, click if found. Returns True if clicked."""
            nonlocal game_image
            point = finder(game_image)
            if point is None:
                # Save the failed frame so you can see what was on screen
                print(f"  [BUTTON NOT FOUND] {button_name}")
                return
            print(f"  [CLICK] {button_name} at {point}")
            left_click(game_window, point, jitter=False)
            time.sleep(1)
            game_image = grab_window_bgr(game_window)
            return True

        success = False
        if action_val == "fold":
            success = _click("fold", extractor.find_fold_button)
        elif action_val == "check":
            success = _click("check", extractor.find_check_button)
        elif action_val == "call":
            success = _click("call", extractor.find_call_button)
        elif action_val == "all_in":
            success = _click("raise", extractor.find_raise_button)
            success = _click("bet", extractor.find_bet_button)
            success = _click("raise_all_in", extractor.find_raise_all_in_button)
            success = _click("all_in", extractor.find_all_in_button)

        elif action_val == "raise":
            # Try both bet and raise buttons — they do the same thing.
            # Click whichever is visible.
            opened = _click("bet", extractor.find_bet_button)
            if not opened:
                opened = _click("raise", extractor.find_raise_button)
            if opened:
                if preset == "half_pot":
                    success = _click("raise 1/2 pot", extractor.find_raise_12_button)
                elif preset == "three_quarter_pot":
                    success = _click("raise 3/4 pot", extractor.find_raise_34_button)
                elif preset == "pot":
                    success = _click("raise pot", extractor.find_raise_pot_button)
                elif preset == "all_in":
                    success = _click("raise all_in", extractor.find_raise_all_in_button)
                else:
                    success = _click("raise", extractor.find_raise_button)

        if not success:
            print(f"  [FAILED] Could not complete {action_val} [{preset}]")
        print("------------------------")

        # Small delay after acting so the UI can update before next poll.
        time.sleep(LOOP_SLEEP_SECONDS)
        move_to_window_corner(game_window)
        


if __name__ == "__main__":
    run()
