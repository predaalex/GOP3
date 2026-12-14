"""Live automated Blackjack player loop."""

from __future__ import annotations

import builtins
import time
from datetime import datetime

from gop3.config import AppConfig, Rect
from gop3.core.capture import find_game_window, grab_window_bgr
from gop3.core.errors import ErrorRecorder
from gop3.core.input import left_click, move_to_window_corner
from gop3.games.blackjack.extractor import BlackjackExtractor
from gop3.games.blackjack.strategy import get_blackjack_action


def _log(*args, **kwargs) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    builtins.print(f"[{timestamp}] ", *args, **kwargs)


def _play_split_hand(
    game_window,
    extractor: BlackjackExtractor,
    cards_position: Rect,
    dealer_total: int,
    stage: str,
) -> None:
    layout = extractor.layout
    while True:
        game_image = grab_window_bgr(game_window)
        try:
            hand_value, is_soft = extractor.extract_total(game_image, cards_position, stage=stage)
        except ValueError:
            left_click(game_window, layout.hit_button)
            time.sleep(3)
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

        if decision == "Stand":
            left_click(game_window, layout.stand_button)
            break
        if decision == "Double":
            left_click(game_window, layout.double_button)
            break
        left_click(game_window, layout.hit_button)
        time.sleep(3)


def run(config: AppConfig | None = None) -> None:
    """Attach to GOP3 and play Blackjack automatically."""
    cfg = config or AppConfig()
    layout = cfg.blackjack
    game_window = find_game_window(title=cfg.window_title, size=cfg.window_size, index=2)
    extractor = BlackjackExtractor(layout=layout, error_recorder=ErrorRecorder())

    while True:
        try:
            game_image = grab_window_bgr(game_window)

            ad_coords = extractor.find_ad_close_button(game_image)
            if ad_coords is not None:
                left_click(game_window, ad_coords)
                _log("CLOSED AD")

            if extractor.has_bet_prompt(game_image):
                left_click(game_window, layout.split_button)

            elif extractor.has_hit_button(game_image):
                try:
                    player_total, is_soft = extractor.extract_total(
                        game_image, layout.player_value, stage="player_card"
                    )
                except ValueError:
                    left_click(game_window, layout.hit_button)
                    move_to_window_corner(game_window)
                    time.sleep(1.5)
                    continue

                try:
                    dealer_total, _ = extractor.extract_total(
                        game_image, layout.dealer_value, stage="dealer_card"
                    )
                except ValueError:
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
                        game_window, extractor, layout.right_split_value, dealer_total, "right_split"
                    )
                    _log("------")
                    _log("Left Hand")
                    _play_split_hand(
                        game_window, extractor, layout.left_split_value, dealer_total, "left_split"
                    )
                else:
                    _log("No match!")
                _log("============")
        except Exception as exc:
            _log(exc)
            left_click(game_window, layout.stand_button)

        move_to_window_corner(game_window)
        time.sleep(1.5)


if __name__ == "__main__":
    run()
