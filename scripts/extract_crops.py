"""Utility to inspect and export opponent card-region crops from a reference table image."""

from __future__ import annotations

from pathlib import Path

import cv2 as cv

from gop3.config import PokerLayout, TEST_IMAGES_DIR
from gop3.core.vision import extract_roi


def main() -> None:
    img_path = TEST_IMAGES_DIR / "full_table.png"
    img = cv.imread(str(img_path), cv.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read {img_path}")

    layout = PokerLayout()
    out_dir = Path(__file__).resolve().parent
    for idx, coord in enumerate(layout.opponents_cards):
        crop = extract_roi(img, coord)
        cv.imshow(f"hand{idx}", crop)
        cv.imwrite(str(out_dir / f"{idx}.png"), crop)
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
