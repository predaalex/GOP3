"""Live automated Blackjack player loop."""

from __future__ import annotations

import argparse
import builtins
from collections import deque
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, Tuple

import cv2 as cv

from gop3.config import AppConfig, ERRORS_DIR, Rect
from gop3.core.capture import find_game_window, grab_window_bgr
from gop3.core.errors import ErrorRecorder
from gop3.core.input import VK_F9, is_key_pressed, left_click, move_to_window_corner
from gop3.games.blackjack.extractor import BlackjackExtractor
from gop3.games.blackjack.strategy import get_blackjack_action


def _log(*args, **kwargs) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    builtins.print(f"[{timestamp}] ", *args, **kwargs)


def _save_example_frame(
    game_image,
    player_total: int,
    dealer_total: int,
    is_soft: bool,
    decision: str,
    base_dir: Path = ERRORS_DIR / "blackjack_examples",
) -> Path:
    """Save a full-window screenshot named for easy review/promotion to test fixtures."""
    now = datetime.now()
    day_dir = base_dir / now.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"s{player_total}" if is_soft else str(player_total)
    filename = f"{prefix}_{dealer_total}__{now.strftime('%H%M%S_%f')}_{decision}.png"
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
        category="blackjack_manual",
        stage="manual_capture",
        game_window_image=primary_img,
        extra={
            "has_current_window": current_img is not None,
            "count": len(history),
            "frames": [
                {
                    "index": idx,
                    "player_total": snap["player_total"],
                    "dealer_total": snap["dealer_total"],
                    "is_soft": snap["is_soft"],
                    "is_pair": snap["is_pair"],
                    "decision": snap["decision"],
                    "captured_at": snap["captured_at"],
                }
                for idx, snap in enumerate(history)
            ],
        },
    )
    for idx, snap in enumerate(history):
        prefix = f"s{snap['player_total']}" if snap["is_soft"] else str(snap["player_total"])
        fname = f"frame_{idx:02d}_{prefix}_{snap['dealer_total']}_{snap['decision']}.png"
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


def _wait_for_hit_button(
    game_window,
    extractor: BlackjackExtractor,
    timeout_s: float = 5.0,
) -> Optional[Any]:
    """Poll until the HIT button is visible (split animation finished), or return None."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        img = grab_window_bgr(game_window)
        if extractor.has_hit_button(img):
            return img
        time.sleep(0.3)
    return None

def _wait_for_stand_button(
    game_window,
    extractor: BlackjackExtractor,
    timeout_s: float = 5.0,
) -> Optional[Any]:
    """Poll until the STAND button is visible (split animation finished), or return None."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        img = grab_window_bgr(game_window)
        if extractor.has_stand_button(img):
            return img
        time.sleep(0.3)
    return None

def _wait_for_double_button(
    game_window,
    extractor: BlackjackExtractor,
    timeout_s: float = 5.0,
) -> Optional[Any]:
    """Poll until the DOUBLE button is visible (split animation finished), or return None."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        img = grab_window_bgr(game_window)
        if extractor.has_double_button(img):
            return img
        time.sleep(0.3)
    return None


def _active_split_coords(game_image, layout) -> Tuple[Rect, str]:
    """Return (coords, stage) for whichever split hand is brighter (currently active)."""
    import numpy as np
    from gop3.core.capture import to_grayscale
    from gop3.core.vision import extract_roi

    gray = to_grayscale(game_image)
    left_mean = float(np.mean(extract_roi(gray, layout.left_split_value)))
    right_mean = float(np.mean(extract_roi(gray, layout.right_split_value)))
    if right_mean >= left_mean:
        return layout.right_split_value, "right_split"
    return layout.left_split_value, "left_split"


def _play_split_hand(
    game_window,
    extractor: BlackjackExtractor,
    cards_position: Rect,
    dealer_total: int,
    stage: str,
    on_snapshot: Optional[Callable[[Dict[str, Any]], None]] = None,
    save_examples: bool = False,
) -> None:
    layout = extractor.layout
    while True:
        game_image = _wait_for_hit_button(game_window, extractor, timeout_s=1.0)
        if game_image is None:
            game_image = _wait_for_stand_button(game_window, extractor, timeout_s=1.0)
        if game_image is None:
            game_image = _wait_for_double_button(game_window, extractor, timeout_s=1.0)

        if game_image is None:
            _log(f"Split hand {stage}: HIT button not visible, moving on.")
            cv.imwrite(f"bj_split_{stage}_hit_not_visible", grab_window_bgr(game_window))
            break

        try:
            hand_value, is_soft = extractor.extract_total(game_image, cards_position, stage=stage)
        except ValueError:
            time.sleep(0.5)
            continue

        allow_double = extractor.has_double_button(game_image)
        _log(f"Player right/left hand total: {hand_value}")
        if hand_value > 20:
            _log("Stop this hand, value > 20")
            break
        _log(f"is_soft: {is_soft}")

        decision = get_blackjack_action(
            hand_value, dealer_total, is_soft=is_soft, is_pair=False, allow_double=allow_double
        )
        _log(decision)

        if on_snapshot is not None:
            on_snapshot(
                {
                    "game_image": game_image,
                    "player_total": hand_value,
                    "dealer_total": dealer_total,
                    "is_soft": is_soft,
                    "is_pair": False,
                    "decision": decision,
                    "captured_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
        if save_examples:
            _save_example_frame(game_image, hand_value, dealer_total, is_soft, decision)

        if decision == "Stand":
            left_click(game_window, layout.stand_button)
            break
        if decision == "Double":
            if allow_double:
                left_click(game_window, layout.double_button)
                break
            left_click(game_window, layout.hit_button)
        else:
            left_click(game_window, layout.hit_button)
        time.sleep(2.0)


def run(config: AppConfig | None = None, save_examples: bool = False) -> None:
    """Attach to GOP3 and play Blackjack automatically.

    Press F9 at any time to save the last decision's game_window + metadata to
    `errors/blackjack_manual/`. Pass `save_examples=True` to save every decision frame.
    """
    cfg = config or AppConfig()
    layout = cfg.blackjack
    game_window = find_game_window(title=cfg.window_title, size=cfg.window_size, index=1)
    recorder = ErrorRecorder()
    extractor = BlackjackExtractor(layout=layout, error_recorder=recorder)
    recent_snapshots: Deque[Dict[str, Any]] = deque(maxlen=5)

    _log("Blackjack bot started. Press F9 anytime to save the last 5 decision frames.")
    if save_examples:
        _log("Auto-saving every decision frame to errors/blackjack_examples/.")

    def _handle_save_hotkey() -> None:
        saved = _save_manual_snapshot(recorder, recent_snapshots, fallback_window=game_window)
        if saved is not None:
            _log(f"[SAVED] Manual snapshot ({len(recent_snapshots)} buffered + current) -> {saved}")

    hotkey_event = threading.Event()
    _start_hotkey_listener(hotkey_event.set)

    while True:
        if hotkey_event.is_set():
            hotkey_event.clear()
            _handle_save_hotkey()

        try:
            game_image = grab_window_bgr(game_window)

            ad_coords = extractor.find_ad_close_button(game_image)
            if ad_coords is not None:
                left_click(game_window, ad_coords)
                _log("CLOSED AD")

            if extractor.has_bet_prompt(game_image):
                left_click(game_window, layout.stand_button)

            elif extractor.has_hit_button(game_image):
                active_roi = layout.player_value
                active_stage = "player_card"
                try:
                    player_total, is_soft = extractor.extract_total(
                        game_image, active_roi, stage=active_stage
                    )
                except ValueError:
                    # If the table is already in a split state, player_value is empty felt;
                    # fall back to whichever split hand is currently highlighted.
                    split_roi, split_stage = _active_split_coords(game_image, layout)
                    try:
                        player_total, is_soft = extractor.extract_total(
                            game_image, split_roi, stage=split_stage
                        )
                        active_roi = split_roi
                        active_stage = split_stage
                    except ValueError as exc:
                        _log(f"OCR error ({exc}) -> fallback Hit")
                        left_click(game_window, layout.hit_button)
                        move_to_window_corner(game_window)
                        time.sleep(1.5)
                        continue

                try:
                    dealer_total, _ = extractor.extract_total(
                        game_image, layout.dealer_value, stage="dealer_card"
                    )
                except ValueError as exc:
                    _log(f"OCR error ({exc}) -> fallback Hit")
                    left_click(game_window, layout.hit_button)
                    move_to_window_corner(game_window)
                    time.sleep(1.5)
                    continue

                is_pair = extractor.has_split_button(game_image)
                _log(f"Dealer Total: {dealer_total}")
                _log(f"Player Total: {player_total}")
                _log(f"is_pair: {is_pair}")
                _log(f"is_soft: {is_soft}")

                decision = get_blackjack_action(
                    player_total, dealer_total, is_soft=is_soft, is_pair=is_pair
                )
                _log(decision)

                recent_snapshots.append(
                    {
                        "game_image": game_image,
                        "player_total": player_total,
                        "dealer_total": dealer_total,
                        "is_soft": is_soft,
                        "is_pair": is_pair,
                        "decision": decision,
                        "captured_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                if save_examples:
                    _save_example_frame(
                        game_image, player_total, dealer_total, is_soft, decision
                    )

                if decision == "Hit":
                    left_click(game_window, layout.hit_button)
                elif decision == "Stand":
                    left_click(game_window, layout.stand_button)
                elif decision == "Double":
                    if extractor.has_double_button(game_image):
                        left_click(game_window, layout.double_button)
                    else:
                        left_click(game_window, layout.hit_button)
                elif decision == "Split":
                    left_click(game_window, layout.split_button)
                    time.sleep(1)
                    _log("------")
                    _log("Right hand")
                    _play_split_hand(
                        game_window,
                        extractor,
                        layout.right_split_value,
                        dealer_total,
                        "right_split",
                        on_snapshot=recent_snapshots.append,
                        save_examples=save_examples,
                    )
                    _log("------")
                    _log("Left Hand")
                    _play_split_hand(
                        game_window,
                        extractor,
                        layout.left_split_value,
                        dealer_total,
                        "left_split",
                        on_snapshot=recent_snapshots.append,
                        save_examples=save_examples,
                    )
                else:
                    _log("No match!")
                _log("============")
        except Exception as exc:
            _log(exc)
            left_click(game_window, layout.stand_button)

        move_to_window_corner(game_window)
        for _ in range(15):
            if hotkey_event.is_set():
                hotkey_event.clear()
                _handle_save_hotkey()
            time.sleep(0.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GOP3 Blackjack bot")
    parser.add_argument(
        "--save-examples",
        action="store_true",
        help="Auto-save every decision frame to errors/blackjack_examples/",
    )
    args = parser.parse_args()
    run(save_examples=args.save_examples)
