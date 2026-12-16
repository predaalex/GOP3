"""Debug script: check template dimensions and match scores on saved failure frames."""
from __future__ import annotations

from pathlib import Path
import cv2 as cv

from gop3.games.poker.extractor import PokerTableExtractor
from gop3.core.vision import match_template_score, match_template_location


def main() -> None:
    fail_dir = Path("tests") / "fixtures" / "poker_buttons"
    images = sorted(fail_dir.glob("*.png"))
    if not images:
        print(f"No images found in {fail_dir}")
        return

    extractor = PokerTableExtractor(debug=False)

    templates_to_test = [
        ("poker_raise_button.png", "raise"),
        ("poker_raise_12.png", "raise 1/2 pot"),
        ("poker_raise_34.png", "raise 3/4 pot"),
        ("poker_raise_pot_button.png", "raise pot"),
        ("poker_raise_all_in_button.png", "raise all_in"),
        ("poker_bet_button.png", "bet"),
        ("poker_fold_button.png", "fold"),
        ("poker_call_button.png", "call"),
        ("poker_check_button.png", "check"),
    ]

    for img_path in images:
        print(f"\n{'='*70}")
        print(f"IMAGE: {img_path.name}")
        print(f"{'='*70}")

        game_image = cv.imread(str(img_path))
        if game_image is None:
            print(f"  Failed to load {img_path}")
            continue

        print(f"  Screenshot size: {game_image.shape[1]}x{game_image.shape[0]}")

        gray = cv.cvtColor(game_image, cv.COLOR_BGR2GRAY)

        for filename, label in templates_to_test:
            template = extractor._template(filename)
            if template is None:
                print(f"  {label:18s}: TEMPLATE MISSING ({filename})")
                continue

            th, tw = template.shape[:2]
            ih, iw = gray.shape[:2]

            # Raw match score
            score = match_template_score(gray, template)

            # Check if template is larger than image
            too_big = " [TOO BIG]" if (tw > iw or th > ih) else ""

            print(
                f"  {label:18s}: score={score:.4f}  "
                f"template={tw}x{th}  screenshot={iw}x{ih}{too_big}"
            )

            # Also try if resizing template to 50% helps (in case template is HD)
            if score < 0.7:
                small = cv.resize(template, (tw // 2, th // 2))
                small_score = match_template_score(gray, small)
                print(
                    f"    -> resized 50%: score={small_score:.4f}  "
                    f"template={tw//2}x{th//2}"
                )


if __name__ == "__main__":
    main()
