"""Interactive helper to capture and label card templates from a live GOP3 window."""

from __future__ import annotations

from pathlib import Path

import cv2 as cv

from gop3.config import PROJECT_ROOT, PokerLayout
from gop3.core.capture import find_game_window, grab_window_gray
from gop3.core.vision import extract_roi


def main() -> None:
    save_dir = PROJECT_ROOT / "cards"
    save_dir.mkdir(parents=True, exist_ok=True)
    layout = PokerLayout()
    game_window = find_game_window(title="GOP3", size=None, activate=False)

    while True:
        game_image = grab_window_gray(game_window)
        cv.imshow("screenshot", game_image)
        key = cv.waitKey(1) & 0xFF

        if key == 32:
            print("Space: ScreenShot!")
            game_image = grab_window_gray(game_window)

            left_card = extract_roi(game_image, layout.left_card)
            right_card = extract_roi(game_image, layout.right_card)
            flop1_card = extract_roi(game_image, layout.flop1)
            flop2_card = extract_roi(game_image, layout.flop2)
            flop3_card = extract_roi(game_image, layout.flop3)
            turn_card = extract_roi(game_image, layout.turn)
            river_card = extract_roi(game_image, layout.river)

            print("Press l, r, or f for position left, right, or flop")
            position_key = cv.waitKey(0) & 0xFF
            flop_position = ""
            if position_key == ord("l"):
                position = "left"
            elif position_key == ord("r"):
                position = "right"
            else:
                position = "flop"
                print("Press 1, 2, 3, 4, or 5 for flop/turn/river position")
                flop_position = chr(cv.waitKey(0) & 0xFF)

            print(f"Position: {position}{flop_position}")
            print("Press h for hearts | c for clubs | d for diamonds | s for spades")
            rank = chr(cv.waitKey(0) & 0xFF)
            print(f"Rank: {rank}")

            print("Press for value 2, 3... 9, T, J, Q, K, A")
            value = chr(cv.waitKey(0) & 0xFF)
            print(f"Value: {value}")

            card_name = f"{rank}{value}"
            position_dir = Path(save_dir) / position
            position_dir.mkdir(parents=True, exist_ok=True)
            card_path = position_dir / f"{card_name}.png"

            if card_path.exists():
                print(f"Card {card_name} already exists in {position}")
                continue

            flop_map = {
                "1": flop1_card,
                "2": flop2_card,
                "3": flop3_card,
                "4": turn_card,
                "5": river_card,
            }
            if position == "flop":
                save_img = flop_map.get(flop_position)
                if save_img is None:
                    print(f"Invalid flop position: {flop_position!r}")
                    continue
            elif position == "left":
                save_img = left_card
            else:
                save_img = right_card

            cv.imwrite(str(card_path), save_img)
            print(f"Saved: {card_path}")
        elif key == ord("q"):
            cv.destroyAllWindows()
            break


if __name__ == "__main__":
    main()
