"""Mouse and input helpers relative to the GOP3 game window."""

from __future__ import annotations

import ctypes
import random
import numpy as np
import pydirectinput

from gop3.config import Point

VK_F9 = 0x78


def is_key_pressed(vk_code: int = VK_F9) -> bool:
    """Return True if the given Windows virtual-key is currently held down."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)
    except AttributeError:
        return False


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

def left_click_middle_template(
    window,
    coords: Point,
    template_image: np.ndarray,
    jitter: bool = True,
    jitter_range: int = 15,
) -> None:
    """Click at window-relative coordinates in the middle of template with optional random offset."""
    x, y = coords
    height, width = template_image.shape[:2]

    x += width // 2
    y += height // 2
    
    if jitter:
            x += random.randrange(-jitter_range, jitter_range)
            y += random.randrange(-jitter_range, jitter_range)
    pydirectinput.click(window.left + x, window.top + y)

def move_to_window_corner(window) -> None:
    """Park the mouse cursor near the top-left of the game window without hitting (0, 0) failsafe."""
    x = max(40, window.left + 40)
    y = max(40, window.top + 40)
    pydirectinput.moveTo(x, y)
