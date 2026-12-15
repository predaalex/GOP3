"""Live Poker hand analyzer loop."""

from __future__ import annotations

import cv2 as cv

from gop3.config import AppConfig
from gop3.core.capture import find_game_window, grab_window_bgr
from gop3.core.errors import ErrorRecorder
from gop3.games.poker import simulation
from gop3.games.poker.extractor import PokerTableExtractor
from gop3.games.poker.strategy import conservative_continue_prob, decide_action_pro
from gop3.core.ocr import format_chip_amount


def run(config: AppConfig | None = None, debug: bool = False) -> None:
    """Attach to the GOP3 window and analyze the current poker hand on Spacebar."""
    cfg = config or AppConfig()
    game_window = find_game_window(title=cfg.window_title, size=cfg.window_size)
    extractor = PokerTableExtractor(
        layout=cfg.poker,
        error_recorder=ErrorRecorder(),
        debug=debug,
    )

    while True:
        game_image = grab_window_bgr(game_window)
        cv.imshow("GOP3", game_image)
        key = cv.waitKey(10) & 0xFF

        if key == 32:  # Spacebar
            state = extractor.extract_state(game_image)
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
                print("------------------------")
                continue

            result = decide_action_pro(
                hand=state.hand,
                board=state.board,
                opponents=state.opponents,
                pot_value=state.pot,
                call_value=state.call_amount,
                min_raise=500,
                max_raise=5000,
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
            print("------------------------")
        elif key == ord("q"):
            cv.destroyAllWindows()
            break


if __name__ == "__main__":
    run()
