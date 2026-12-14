"""Interactive coordinate picker: click two corners on a screenshot to print ROI coords."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2 as cv

from gop3.config import TEST_IMAGES_DIR


def main(image_path: Path | None = None) -> None:
    target = image_path or (TEST_IMAGES_DIR / "full_table.png")
    image = cv.imread(str(target))
    if image is None:
        print(f"Error: Image not found or unable to load: {target}")
        return

    coords: list[tuple[int, int]] = []

    def click_event(event, x, y, _flags, _param):
        if event == cv.EVENT_LBUTTONDOWN:
            coords.append((x, y))
            if len(coords) == 2:
                print(coords)
                coords.clear()

            cv.circle(image, (x, y), 5, (255, 0, 0), -1)
            cv.putText(
                image, f"{x}, {y}", (x + 10, y + 10),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv.LINE_AA,
            )
            cv.imshow("image", image)

    cv.imshow("image", image)
    cv.setMouseCallback("image", click_event)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    arg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(arg_path)
