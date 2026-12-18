"""Live Poker hand analyzer loop.

Automatically plays GOP3 poker by detecting when it is the player's turn
(fold button visible on screen) and executing the highest-EV action.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional

import cv2 as cv

from gop3.config import AppConfig, ERRORS_DIR
from gop3.core.capture import find_game_window, grab_window_bgr
from gop3.core.errors import ErrorRecorder
from gop3.core.input import VK_F9, is_key_pressed, left_click, move_to_window_corner
from gop3.games.poker import simulation
from gop3.games.poker.extractor import PokerTableExtractor
from gop3.games.poker.strategy import conservative_continue_prob, decide_action_pro
from gop3.core.ocr import format_chip_amount
from gop3.games.poker.action_executor import translate_strategy_to_game_action

LOOP_SLEEP_SECONDS = 0.3
MAX_SNAPSHOTS = 9


def _save_example_frame(
    game_image,
    hand,
    board,
    opponents,
    my_money,
    pot,
    call_amount,
    decision,
    base_dir: Path = ERRORS_DIR / "poker_examples",
) -> Path:
    """Save a full-window screenshot named for easy review/promotion to test fixtures."""
    now = datetime.now()
    day_dir = base_dir / now.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    hand_str = "-".join(hand) if hand else "unknown"
    filename = f"{hand_str}__{now.strftime('%H%M%S_%f')}_{decision}.png"
    target = day_dir / filename
    cv.imwrite(str(target), game_image)
    return target


def _save_manual_snapshot(
    recorder: ErrorRecorder,
    snapshots: Deque[Dict[str, Any]],
    fallback_window=None,
) -> Optional[Path]:
    """Persist current window + rolling buffer of recent decision frames via ErrorRecorder."""
    current_img = grab_window_bgr(fallback_window) if fallback_window is not None else None
    history = list(snapshots)

    if current_img is None and not history:
        return None

    primary_img = current_img if current_img is not None else history[-1]["game_image"]
    bundle_dir = recorder.record(
        category="poker_manual",
        stage="manual_capture",
        game_window_image=primary_img,
        extra={
            "has_current_window": current_img is not None,
            "count": len(history),
            "frames": [
                {
                    "index": idx,
                    "hand": snap["hand"],
                    "board": snap["board"],
                    "opponents": snap["opponents"],
                    "my_money": snap["my_money"],
                    "pot": snap["pot"],
                    "call_amount": snap["call_amount"],
                    "decision": snap["decision"],
                    "captured_at": snap["captured_at"],
                }
                for idx, snap in enumerate(history)
            ],
        },
    )
    for idx, snap in enumerate(history):
        hand_str = "-".join(snap["hand"]) if snap["hand"] else "unknown"
        fname = f"frame_{idx:02d}_{hand_str}__{snap['decision']}.png"
        cv.imwrite(str(bundle_dir / fname), snap["game_image"])
    return bundle_dir


def _start_hotkey_listener(on_hotkey: Callable[[], None], vk_code: int = VK_F9) -> threading.Event:
    """Watch for global F9 presses in a background thread so taps during OCR are never missed."""
    stop_event = threading.Event()

    def _watch() -> None:
        was_down = is_key_pressed(vk_code)
        while not stop_event.is_set():
            is_down = is_key_pressed(vk_code)
            if is_down and not was_down:
                on_hotkey()
            was_down = is_down
            time.sleep(0.05)

    thread = threading.Thread(target=_watch, daemon=True)
    thread.start()
    return stop_event


def _sleep_with_hotkey(
    seconds: float,
    on_hotkey: Callable[[], None],
    vk_code: int = VK_F9,
) -> None:
    """Sleep in short intervals while listening for a global save hotkey."""
    deadline = time.monotonic() + seconds
    was_down = is_key_pressed(vk_code)
    while time.monotonic() < deadline:
        is_down = is_key_pressed(vk_code)
        if is_down and not was_down:
            on_hotkey()
        was_down = is_down
        time.sleep(0.1)


def run(config: AppConfig | None = None, debug: bool = False, save_examples: bool = False) -> None:
    """Attach to the GOP3 window and play poker automatically.

    Scans for the fold button each loop iteration. When it is visible,
    it is the player's turn — extract table state, compute the best EV
    action, and execute it on screen.

    Press F9 at any time to save the last `MAX_SNAPSHOTS` decision frames +
    current window to `errors/poker_manual/`.
    """
    cfg = config or AppConfig()
    game_window = find_game_window(title=cfg.window_title, size=cfg.window_size)
    extractor = PokerTableExtractor(
        layout=cfg.poker,
        error_recorder=ErrorRecorder(),
        debug=debug,
    )
    recorder = ErrorRecorder()
    recent_snapshots: Deque[Dict[str, Any]] = deque(maxlen=MAX_SNAPSHOTS)

    print("Poker bot started. Scanning for your turn...")
    print(f"Press F9 anytime to save the last {MAX_SNAPSHOTS} decision frames.")
    if save_examples:
        print("Auto-saving every decision frame to errors/poker_examples/.")

    def _handle_save_hotkey() -> None:
        saved = _save_manual_snapshot(recorder, recent_snapshots, fallback_window=game_window)
        if saved is not None:
            print(f"[SAVED] Manual snapshot ({len(recent_snapshots)} buffered + current) -> {saved}")

    hotkey_event = threading.Event()
    _start_hotkey_listener(hotkey_event.set)

    while True:
        if hotkey_event.is_set():
            hotkey_event.clear()
            _handle_save_hotkey()

        game_image = grab_window_bgr(game_window)

        # Detect "my turn" by checking if the fold button is visible.
        fold_point = extractor.find_fold_button(game_image)
        if fold_point is None:
            # Not our turn — wait and poll again (still listening for hotkey).
            _sleep_with_hotkey(LOOP_SLEEP_SECONDS, _handle_save_hotkey)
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
            _sleep_with_hotkey(LOOP_SLEEP_SECONDS, _handle_save_hotkey)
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

        decision = game_action.action.value
        print(f"Action: {decision.upper()} | {game_action.description}")

        # Record the decision frame so an F9 manual capture can replay it.
        recent_snapshots.append(
            {
                "game_image": game_image,
                "hand": list(state.hand),
                "board": list(state.board),
                "opponents": state.opponents,
                "my_money": my_money,
                "pot": state.pot,
                "call_amount": state.call_amount,
                "decision": decision,
                "captured_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        if save_examples:
            _save_example_frame(
                game_image,
                state.hand,
                state.board,
                state.opponents,
                my_money,
                state.pot,
                state.call_amount,
                decision,
            )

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

        move_to_window_corner(game_window)
        _sleep_with_hotkey(LOOP_SLEEP_SECONDS, _handle_save_hotkey)
        


if __name__ == "__main__":
    run()
