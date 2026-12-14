"""Template-matching and SIFT card classification for Poker."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2 as cv
import numpy as np

from gop3.config import CARDS_V2_DIR
from gop3.core.vision import calculate_sift_similarity, match_template_score


def classify_card_legacy(
    image: np.ndarray,
    position: str,
    cards_root: Path,
    algorithm: str = "SIFT",
) -> Tuple[str, float]:
    """Legacy full-card classifier using SIFT or matchTemplate."""
    cards_path = cards_root / position
    best_score = 0.0
    best_card = ""

    for template_path in sorted(cards_path.iterdir()):
        template_img = cv.imread(str(template_path), cv.IMREAD_GRAYSCALE)
        if template_img is None:
            continue
        if algorithm == "SIFT":
            score = float(calculate_sift_similarity(template_img, image))
        else:
            score = match_template_score(image, template_img)

        if score > best_score:
            best_card = template_path.stem
            best_score = score

    return best_card, best_score


def get_card_value_or_rank(
    image: np.ndarray,
    position: str,
    value_or_rank: str,
    cards_dir: Path = CARDS_V2_DIR,
    threshold: float = 0.5,
) -> Optional[str]:
    """Classify the card rank or value by matching against templates in cards_v2."""
    if "left" in position:
        pos_dir = cards_dir / "left"
    elif "right" in position:
        pos_dir = cards_dir / "right"
    elif "flop" in position:
        pos_dir = cards_dir / "flop"
    else:
        raise ValueError(f"Unsupported card position: {position!r}")

    target_dir = pos_dir / value_or_rank
    best_score = 0.0
    best_label = ""

    for template_path in sorted(target_dir.iterdir()):
        if not template_path.is_file():
            continue
        template_img = cv.imread(str(template_path), cv.IMREAD_GRAYSCALE)
        if template_img is None:
            continue
        score = match_template_score(image, template_img)
        if score > best_score:
            best_label = template_path.stem
            best_score = score

    return best_label if best_score > threshold else None


def classify_card_v2(
    image: np.ndarray,
    position: str,
    cards_dir: Path = CARDS_V2_DIR,
    threshold: float = 0.5,
) -> Optional[Tuple[str, str]]:
    """Return (value, rank) for a cropped card image, or None if not matched."""
    value = get_card_value_or_rank(image, position, "value", cards_dir=cards_dir, threshold=threshold)
    rank = get_card_value_or_rank(image, position, "rank", cards_dir=cards_dir, threshold=threshold)
    if value is None or rank is None:
        return None
    return value, rank
