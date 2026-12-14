"""Mouse and input helpers relative to the GOP3 game window."""

from __future__ import annotations

import random

import pydirectinput

from gop3.config import Point


def left_click(
    window,
    coords: Point,
    jitter: bool = True,
    jitter_range: int = 15,
) -> None:
    """Click at window-relative coordinates with optional random offset."""
    x, y = coords
    if jitter:
        x += random.randrange(-jitter_range, jitter_range)
        y += random.randrange(-jitter_range, jitter_range)
    pydirectinput.click(window.left + x, window.top + y)


def move_to_window_corner(window) -> None:
    """Park the mouse cursor near the top-left of the game window without hitting (0, 0) failsafe."""
    x = max(10, window.left + 10)
    y = max(10, window.top + 10)
    pydirectinput.moveTo(x, y)
