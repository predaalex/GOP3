"""Centralized paths, window settings, and ROI coordinate layouts for GOP3."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

Rect = Tuple[Tuple[int, int], Tuple[int, int]]
Point = Tuple[int, int]


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESOURCES_DIR: Path = PROJECT_ROOT / "resources"
CARDS_V2_DIR: Path = PROJECT_ROOT / "cards_v2"
PLAYER_DETECTION_DIR: Path = PROJECT_ROOT / "player_detection_imgs"
ERRORS_DIR: Path = PROJECT_ROOT / "errors"
TEST_IMAGES_DIR: Path = RESOURCES_DIR / "test_images"

DEFAULT_WINDOW_TITLE: str = "GOP"
DEFAULT_WINDOW_SIZE: Point = (1624, 942)
DEFAULT_TESSERACT_CMD: str = os.environ.get(
    "TESSERACT_CMD",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


@dataclass(frozen=True)
class PokerLayout:
    """Screen coordinates (relative to the 1624x942 game window) for 5-player Texas Hold'em."""

    left_card: Rect = ((742, 560), (818, 649))
    right_card: Rect = ((817, 556), (876, 649))
    flop1: Rect = ((610, 357), (681, 455))
    flop2: Rect = ((692, 358), (765, 454))
    flop3: Rect = ((776, 358), (846, 454))
    turn: Rect = ((859, 359), (929, 455))
    river: Rect = ((941, 360), (1012, 454))
    pot: Rect = ((672, 281), (949, 350))
    call_button: Rect = ((766, 847), (1100, 915))
    my_money: Rect = ((918, 727), (1030, 765))
    bank_balance: Rect = ((208, 42), (372, 82))
    opponents_cards: Tuple[Rect, ...] = (
        ((470, 260), (560, 380)),
        ((1060, 260), (1160, 390)),
        ((1030, 500), (1130, 610)),
        ((490, 500), (590, 610)),
    )


@dataclass(frozen=True)
class BlackjackLayout:
    """Screen coordinates (relative to the 1624x942 game window) for Blackjack."""

    dealer_value: Rect = ((770, 230), (850, 280))
    player_value: Rect = ((770, 620), (850, 670))
    right_split_value: Rect = ((886, 625), (963, 667))
    left_split_value: Rect = ((648, 625), (727, 667))
    hit_button: Point = (588, 875)
    stand_button: Point = (811, 874)
    double_button: Point = (1035, 875)
    split_button: Point = (1257, 872)


@dataclass(frozen=True)
class SlotLayout:
    """Screen coordinates (relative to the 1624x942 game window) for Slot Machine."""

    action_button_roi: Rect = ((691, 710), (935, 809))
    action_button_click: Point = ((691 + 935) // 2, (710 + 809) // 2)
    spin_button_click: Point = (1333, 861)


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration bundle."""

    window_title: str = DEFAULT_WINDOW_TITLE
    window_size: Point = DEFAULT_WINDOW_SIZE
    tesseract_cmd: str = DEFAULT_TESSERACT_CMD
    poker: PokerLayout = field(default_factory=PokerLayout)
    blackjack: BlackjackLayout = field(default_factory=BlackjackLayout)
    slots: SlotLayout = field(default_factory=SlotLayout)
