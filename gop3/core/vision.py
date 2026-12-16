"""Shared OpenCV cropping, template matching, and SIFT similarity utilities."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from gop3.config import Point, Rect


def extract_roi(image: np.ndarray, coords: Rect) -> np.ndarray:
    """Extract a cropped region of interest given ((x1, y1), (x2, y2))."""
    (x1, y1), (x2, y2) = coords
    return image[y1:y2, x1:x2]


def match_template_score(image: np.ndarray, template: np.ndarray) -> float:
    """Return the normalized cross-correlation peak score between image and template."""
    if image.shape[0] < template.shape[0] or image.shape[1] < template.shape[1]:
        return 0.0
    result = cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv.minMaxLoc(result)
    return float(max_val)


def match_template_location(image: np.ndarray, template: np.ndarray) -> Point:
    """Return the top-left (x, y) match location between image and template."""
    if image.shape[0] < template.shape[0] or image.shape[1] < template.shape[1]:
        return (0, 0)
    result = cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv.minMaxLoc(result)
    return (int(max_loc[0]), int(max_loc[1]))


def calculate_sift_similarity(image1: np.ndarray, image2: np.ndarray) -> int:
    """Compute similarity between two grayscale images using SIFT good-match count."""
    sift = cv.SIFT_create(nfeatures=100)
    _, descriptors1 = sift.detectAndCompute(image1, None)
    _, descriptors2 = sift.detectAndCompute(image2, None)

    if descriptors1 is None or descriptors2 is None:
        return 0

    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(descriptors1, descriptors2, k=2)

    good_matches = [
        m for match_pair in matches if len(match_pair) == 2
        for m, n in [match_pair] if m.distance < 0.75 * n.distance
    ]
    return len(good_matches)
