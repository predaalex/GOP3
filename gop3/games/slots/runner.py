"""Live automated Slot Machine spinner."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import cv2 as cv
import numpy as np

from gop3.config import AppConfig, RESOURCES_DIR, SlotLayout
from gop3.core.capture import find_game_window, grab_window_gray
from gop3.core.input import left_click
from gop3.core.vision import extract_roi, match_template_score


def load_slot_templates(
    layout: SlotLayout, resources_dir: Path = RESOURCES_DIR
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and crop the collect, continue, and start button templates."""
    names = (
        "slot_machine_collect.png",
        "slot_machine_continue.png",
        "slot_machine_start.png",
    )
    templates = []
    for name in names:
        img = cv.imread(str(resources_dir / name), cv.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Slot template not found: {resources_dir / name}")
        templates.append(extract_roi(img, layout.action_button_roi))
    return tuple(templates)  # type: ignore[return-value]


def check_buttons(
    game_img: np.ndarray,
    game_window,
    layout: SlotLayout,
    templates: Tuple[np.ndarray, np.ndarray, np.ndarray],
    threshold: float = 0.9,
) -> bool:
    """Click the collect/continue/start button if any template matches the frame."""
    collect_img, continue_img, start_img = templates
    similarity = max(
        match_template_score(game_img, collect_img),
        match_template_score(game_img, continue_img),
        match_template_score(game_img, start_img),
    )
    if similarity > threshold:
        left_click(game_window, layout.action_button_click, jitter_range=5)
        return True
    return False


def run(config: AppConfig | None = None) -> None:
    """Attach to GOP3 and spin the slot machine continuously."""
    cfg = config or AppConfig()
    layout = cfg.slots
    templates = load_slot_templates(layout)
    game_window = find_game_window(title=cfg.window_title, size=cfg.window_size, activate=False)
    print(f"current game window size = {game_window.size}")

    counter = 0
    while True:
        curr_game_img = grab_window_gray(game_window)
        left_click(game_window, layout.spin_button_click, jitter_range=5)
        counter += 1

        if counter % 10 == 0:
            check_buttons(curr_game_img, game_window, layout, templates)
            counter = 0

        time.sleep(0.2)


if __name__ == "__main__":
    run()
