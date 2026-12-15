"""Poker button template-matching tests.

Tests that the PokerTableExtractor can locate action buttons on saved
screenshots. The fixture images in ``tests/fixtures/poker_buttons/`` were
captured from live GOP3 sessions where the raise button was expected but
not visible; they contain a CALL button (score ~0.90) and no fold/raise
buttons (scores < 0.7).

These tests validate:
  * The extractor's find_*_button() methods return correct results
  * Template matching scores are above/below the 0.7 threshold as expected
  * Saved failure frames can be used for regression testing
"""

from __future__ import annotations

from pathlib import Path

import cv2 as cv
import pytest

from gop3.games.poker.extractor import PokerTableExtractor

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "poker_buttons"

# Expected results for each fixture image.
# Format: filename -> {found: [button names], not_found: [button names]}
EXPECTED_RESULTS: dict[str, dict[str, list[str]]] = {
    "raise_1797357121529.png": {
        "found": ["fold", "call", "raise"],
        "not_found": ["check", "all_in", "bet"],
    },
    "raise_1797357175717.png": {
        "found": ["fold", "call", "raise"],
        "not_found": ["check", "all_in", "bet"],
    },
    "raise_1797360580761.png": {
        "found": ["fold", "call", "raise"],
        "not_found": ["check", "all_in", "bet"],
    },
    
}


def _discover_fixtures() -> list[Path]:
    if not FIXTURES_DIR.exists():
        return []
    return sorted(p for p in FIXTURES_DIR.iterdir() if p.suffix.lower() == ".png")


@pytest.mark.parametrize("fixture_path", _discover_fixtures(), ids=lambda p: p.name)
def test_poker_button_detection(fixture_path: Path) -> None:
    """Verify button detection on a saved fixture image."""
    extractor = PokerTableExtractor(debug=False)
    game_image = cv.imread(str(fixture_path))
    assert game_image is not None, f"Failed to load fixture image: {fixture_path}"

    expected = EXPECTED_RESULTS.get(fixture_path.name)
    if expected is None:
        pytest.skip(f"No expected results defined for {fixture_path.name}")

    # Test found buttons
    for button_name in expected["found"]:
        finder = getattr(extractor, f"find_{button_name}_button", None)
        assert finder is not None, f"Extractor has no find_{button_name}_button method"
        point = finder(game_image)
        assert point is not None, (
            f"Expected {button_name} button to be found in {fixture_path.name}"
        )

    # Test not-found buttons
    for button_name in expected["not_found"]:
        finder = getattr(extractor, f"find_{button_name}_button", None)
        assert finder is not None, f"Extractor has no find_{button_name}_button method"
        point = finder(game_image)
        assert point is None, (
            f"Did not expect {button_name} button in {fixture_path.name}, but found it at {point}"
        )


def test_poker_button_templates_load() -> None:
    """Verify all poker button template files exist and load correctly."""
    extractor = PokerTableExtractor(debug=False)
    expected_templates = [
        "poker_fold_button.png",
        "poker_check_button.png",
        "poker_call_button.png",
        "poker_bet_button.png",
        "poker_all_in_button.png",
        "poker_raise_12.png",
        "poker_raise_34.png",
        "poker_raise_pot_button.png",
        "poker_raise_all_in_button.png",
        "poker_raise_button.png",
        "poker_raise_button_v2.png",
    ]
    for filename in expected_templates:
        template = extractor._template(filename)
        assert template is not None, f"Template {filename} failed to load"
        assert template.ndim == 2, f"Template {filename} is not grayscale"
        assert template.shape[0] > 0 and template.shape[1] > 0, (
            f"Template {filename} has zero size"
        )
