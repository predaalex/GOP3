"""Window discovery and screenshot capture helpers."""

from __future__ import annotations

import time
from typing import Tuple

import cv2 as cv
import numpy as np
import pygetwindow
from PIL import ImageGrab

from gop3.config import DEFAULT_WINDOW_SIZE, DEFAULT_WINDOW_TITLE, Point


def find_game_window(
    title: str = DEFAULT_WINDOW_TITLE,
    index: int = 1,
    size: Point | None = DEFAULT_WINDOW_SIZE,
    activate: bool = True,
):
    """Locate, optionally restore/activate, and resize the target game window."""
    windows = pygetwindow.getWindowsWithTitle(title)
    if len(windows) <= index:
        raise RuntimeError(
            f"Expected at least {index + 1} windows matching {title!r}, found {len(windows)}."
        )
    window = windows[index]
    if getattr(window, "isMinimized", False):
        window.restore()
    if activate:
        window.activate()
    if size is not None:
        window.resizeTo(size[0], size[1])
    time.sleep(0.2)
    print(f"Attached to window {window.title!r} at ({window.left}, {window.top}) size={window.size}")
    return window


def grab_window_bgr(window) -> np.ndarray:
    """Capture the game window bounding box as a BGR OpenCV image."""
    x, y, width, height = window.left, window.top, window.width, window.height
    screenshot = ImageGrab.grab(bbox=(x, y, x + width, y + height))
    rgb = np.array(screenshot)
    return cv.cvtColor(rgb, cv.COLOR_RGB2BGR)


def grab_window_gray(window) -> np.ndarray:
    """Capture the game window bounding box as a grayscale OpenCV image."""
    return to_grayscale(grab_window_bgr(window))


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to grayscale, or return as-is if already 2D."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv.cvtColor(image, cv.COLOR_BGRA2GRAY)
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
