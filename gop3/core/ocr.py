"""OCR preprocessing, Tesseract invocation, and chip amount parsing."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import cv2 as cv
import numpy as np
import pytesseract

from gop3.config import DEFAULT_TESSERACT_CMD


def configure_tesseract(tesseract_cmd: str = DEFAULT_TESSERACT_CMD) -> None:
    """Point pytesseract at the configured Tesseract executable."""
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


def preprocess_for_tesseract(
    image: np.ndarray,
    min_val: int = 230,
    max_val: int = 250,
    thresh_function: int = cv.THRESH_BINARY_INV,
) -> np.ndarray:
    """Apply threshold, Gaussian blur, and morphological closing before OCR."""
    _, thresh_img = cv.threshold(image, min_val, max_val, thresh_function)
    blurred_img = cv.GaussianBlur(thresh_img, (3, 3), 0)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (2, 2))
    return cv.morphologyEx(blurred_img, cv.MORPH_CLOSE, kernel)


def image_to_text_with_debug(
    image: np.ndarray,
    min_val: int = 230,
    max_val: int = 250,
    thresh_function: int = cv.THRESH_BINARY_INV,
) -> Tuple[str, np.ndarray]:
    """Run Tesseract OCR on a preprocessed image and return (text, processed_img)."""
    configure_tesseract()
    processed_img = preprocess_for_tesseract(
        image,
        min_val=min_val,
        max_val=max_val,
        thresh_function=thresh_function,
    )
    text = pytesseract.image_to_string(processed_img)
    return text, processed_img


def image_to_text(
    image: np.ndarray,
    min_val: int = 230,
    max_val: int = 250,
    thresh_function: int = cv.THRESH_BINARY_INV,
) -> str:
    """Run Tesseract OCR on a preprocessed image and return the extracted text."""
    text, _ = image_to_text_with_debug(
        image,
        min_val=min_val,
        max_val=max_val,
        thresh_function=thresh_function,
    )
    return text


def parse_chip_amount(number_string: str) -> Optional[int]:
    """Parse chip strings like '40,000', '10.6M', '1.5B', or '500K' into an integer.

    Poker chip amounts are whole chips, so both ``,`` and ``.`` are treated as
    thousands separators. EasyOCR frequently confuses the two (e.g. ``3,051.478``
    or ``57.728``), so stripping either separator recovers the intended integer.
    Magnitude suffixes (M/K/B) keep a genuine decimal point, e.g. ``10.6M`` -> 10,600,000.

    Returns None if the string cannot be parsed cleanly.
    """
    if not number_string:
        return None

    cleaned = number_string.strip()
    if not cleaned:
        return None

    upper = cleaned.upper()
    multiplier = 1
    num_part = upper
    for suffix, mult in (("M", 1_000_000), ("B", 1_000_000_000), ("K", 1_000)):
        if upper.endswith(suffix):
            multiplier = mult
            num_part = upper[: -len(suffix)]
            break

    try:
        if multiplier != 1:
            # Genuine decimal for magnitude suffixes (e.g. "10.6", "1.5").
            # Commas here are thousands separators; drop them before float().
            numeric = float(num_part.replace(",", ""))
            return int(numeric * multiplier)
        # Whole chip amount: treat "," and "." as thousands separators.
        digits_only = num_part.replace(",", "").replace(".", "")
        if not digits_only or not digits_only.isdigit():
            return None
        return int(digits_only)
    except (ValueError, TypeError):
        return None


def preprocess_for_easyocr(
    image: np.ndarray,
    min_val: int = 230,
    max_val: int = 255,
) -> np.ndarray:
    """Threshold the image so EasyOCR sees clean high-contrast text.

    Poker table chip values are white text on a dark background.
    THRESH_BINARY_INV turns them into black text on white, which EasyOCR
    reads more reliably. This removes stray pixels and anti-aliasing that
    can cause EasyOCR to hallucinate extra digits (e.g. ``653,684`` instead
    of ``53,684``).
    """
    _, thresh_img = cv.threshold(image, min_val, max_val, cv.THRESH_BINARY_INV)
    return thresh_img


def pick_best_detection(
    detections: List[str], validator: Optional[Callable[[str], bool]] = None
) -> str:
    """Return the longest detection that passes `validator` (if provided).

    `validator` is a callable taking a detection string and returning bool.
    Falls back to the longest detection overall when no validator is given,
    or to ``""`` when nothing is usable.
    """
    if not detections:
        return ""
    if validator is None:
        return max(detections, key=len)
    valid = [d for d in detections if validator(d)]
    return max(valid, key=len) if valid else ""


def format_chip_amount(value: Optional[int]) -> str:
    """Format a chip amount for console output with M/K/B suffixes.

    Console-only display helper; the underlying integer value is unchanged.
    Only shortens exact multiples so round numbers stay readable while
    non-exact values print in full:

        0        -> "0"
        1000     -> "1k"
        5000     -> "5k"
        1001     -> "1001"   (not an exact thousand)
        1000000  -> "1M"
        2000000  -> "2M"
        1000001  -> "1000001" (not an exact million)
        1000000000 -> "1B"
        None     -> "N/A"
    """
    if value is None:
        return "N/A"
    if value == 0:
        return "0"
    if value >= 1_000_000_000 and value % 1_000_000_000 == 0:
        return f"{value // 1_000_000_000}B"
    if value >= 1_000_000 and value % 1_000_000 == 0:
        return f"{value // 1_000_000}M"
    if value >= 1_000 and value % 1_000 == 0:
        return f"{value // 1_000}k"
    return str(value)
