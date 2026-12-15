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

    Returns None if the string cannot be parsed cleanly.
    """
    if not number_string:
        return None

    cleaned = number_string.strip().replace(",", "")
    if not cleaned:
        return None

    try:
        upper = cleaned.upper()
        if "M" in upper:
            return int(float(upper.replace("M", "")) * 1_000_000)
        if "B" in upper:
            return int(float(upper.replace("B", "")) * 1_000_000_000)
        if "K" in upper:
            return int(float(upper.replace("K", "")) * 1_000)
        return int(cleaned)
    except (ValueError, TypeError):
        return None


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
