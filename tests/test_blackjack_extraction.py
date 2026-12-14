"""Screenshot-driven extraction tests for GOP3 Blackjack table reading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2 as cv
import pytest

from gop3.config import ERRORS_DIR, PROJECT_ROOT
from gop3.core.errors import ErrorRecorder
from gop3.games.blackjack.extractor import BlackjackExtractor

FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "blackjack"


@dataclass(frozen=True)
class BlackjackFixtureExpectation:
    """Expected totals parsed from `<player>_<dealer>[__<label>].png`."""

    path: Path
    player_total: int
    player_is_soft: bool
    dealer_total: int
    is_pair: Optional[bool] = None


def _parse_total_token(token: str) -> Tuple[int, bool, bool]:
    """Parse '10', 's18' (soft), 'p12' (pair), 'sp12'/'ps12' (soft+pair), or '1-11'."""
    cleaned = token.strip().lower()
    if "-" in cleaned:
        _, high = cleaned.split("-", 1)
        return int(high), True, False

    is_soft = False
    is_pair = False
    while cleaned and cleaned[0] in ("s", "p"):
        if cleaned[0] == "s":
            is_soft = True
        elif cleaned[0] == "p":
            is_pair = True
        cleaned = cleaned[1:]

    return int(cleaned), is_soft, is_pair


def parse_blackjack_fixture_filename(image_path: Path) -> BlackjackFixtureExpectation:
    """Parse `<playerTotal>_<dealerTotal>[__<label>].png` (plus optional `<stem>.json`)."""
    core_stem = image_path.stem.split("__", 1)[0]
    parts = core_stem.split("_")
    if len(parts) != 2:
        raise ValueError(
            f"Fixture {image_path.name!r} must follow '<playerTotal>_<dealerTotal>[__<label>].png'."
        )

    player_total, player_is_soft, player_is_pair = _parse_total_token(parts[0])
    dealer_total, _, _ = _parse_total_token(parts[1])

    sidecar_path = image_path.with_suffix(".json")
    sidecar = {}
    if sidecar_path.is_file():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))

    is_pair = sidecar.get("is_pair", True if player_is_pair else None)

    return BlackjackFixtureExpectation(
        path=image_path,
        player_total=player_total,
        player_is_soft=player_is_soft,
        dealer_total=dealer_total,
        is_pair=is_pair,
    )


def discover_blackjack_fixtures() -> List[Path]:
    """Return all PNG test fixtures in `tests/fixtures/blackjack/`."""
    if not FIXTURES_DIR.exists():
        return []
    return sorted(p for p in FIXTURES_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".png")


@pytest.fixture(scope="module")
def blackjack_extractor() -> BlackjackExtractor:
    """Reuse one EasyOCR reader instance across all Blackjack fixture tests."""
    return BlackjackExtractor(
        error_recorder=ErrorRecorder(ERRORS_DIR / "test_failures"),
        gpu=True,
    )


@pytest.mark.parametrize(
    "fixture_path",
    discover_blackjack_fixtures(),
    ids=lambda path: path.name,
)
def test_extract_blackjack_values(
    fixture_path: Path, blackjack_extractor: BlackjackExtractor
) -> None:
    """Verify player total, soft flag, and dealer total extraction from screenshots."""
    expected = parse_blackjack_fixture_filename(fixture_path)
    image = cv.imread(str(fixture_path), cv.IMREAD_UNCHANGED)
    assert image is not None, f"Failed to load fixture image: {fixture_path}"

    layout = blackjack_extractor.layout
    player_total, is_soft = blackjack_extractor.extract_total(
        image, layout.player_value, stage="player_card"
    )
    dealer_total, _ = blackjack_extractor.extract_total(
        image, layout.dealer_value, stage="dealer_card"
    )

    assert (player_total, is_soft, dealer_total) == (
        expected.player_total,
        expected.player_is_soft,
        expected.dealer_total,
    ), (
        f"[{fixture_path.name}] Extracted (player={player_total}, soft={is_soft}, "
        f"dealer={dealer_total}) != expected "
        f"(player={expected.player_total}, soft={expected.player_is_soft}, dealer={expected.dealer_total})"
    )

    if expected.is_pair is not None:
        assert blackjack_extractor.has_split_button(image) == expected.is_pair
