"""Screenshot-driven extraction tests for GOP3 Poker table reading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2 as cv
import pytest

from gop3.config import ERRORS_DIR, PROJECT_ROOT
from gop3.core.errors import ErrorRecorder
from gop3.core.ocr import parse_chip_amount
from gop3.games.poker.extractor import PokerTableExtractor

FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "poker_table"


@dataclass(frozen=True)
class TableFixtureExpectation:
    """Expected table values parsed from a screenshot filename (and optional sidecar JSON)."""

    path: Path
    my_money: Optional[int]
    pot: Optional[int]
    call_amount: Optional[int]
    hand: Optional[List[str]] = None
    board: Optional[List[str]] = None
    opponents: Optional[int] = None


def _parse_optional_amount(token: str) -> Optional[int]:
    lowered = token.strip().lower()
    if lowered in {"na", "none", "_"}:
        return None
    value = parse_chip_amount(token)
    if value is None:
        raise ValueError(f"Invalid chip amount token in fixture filename: {token!r}")
    return value


def _parse_call_token(token: str, my_money: Optional[int]) -> Optional[int]:
    lowered = token.strip().lower()
    if lowered in {"0", "check"}:
        return 0
    if lowered == "allin":
        return my_money
    if lowered in {"na", "none", "_"}:
        return None
    return _parse_optional_amount(token)


def parse_fixture_filename(image_path: Path) -> TableFixtureExpectation:
    """Parse `<myMoney>_<pot>_<call>[__<label>].png` (plus optional `<stem>.json`)."""
    core_stem = image_path.stem.split("__", 1)[0]
    parts = core_stem.split("_")
    if len(parts) != 3:
        raise ValueError(
            f"Fixture {image_path.name!r} must follow '<myMoney>_<pot>_<call>[__<label>].png'."
        )

    my_money_tok, pot_tok, call_tok = parts
    my_money = _parse_optional_amount(my_money_tok)
    pot = _parse_optional_amount(pot_tok)
    call_amount = _parse_call_token(call_tok, my_money=my_money)

    sidecar_path = image_path.with_suffix(".json")
    sidecar = {}
    if sidecar_path.is_file():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))

    return TableFixtureExpectation(
        path=image_path,
        my_money=my_money,
        pot=pot,
        call_amount=call_amount,
        hand=sidecar.get("hand"),
        board=sidecar.get("board"),
        opponents=sidecar.get("opponents"),
    )


def discover_poker_fixtures() -> List[Path]:
    """Return all PNG test fixtures in `tests/fixtures/poker_table/`."""
    if not FIXTURES_DIR.exists():
        return []
    return sorted(p for p in FIXTURES_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".png")


@pytest.mark.parametrize(
    "fixture_path",
    discover_poker_fixtures(),
    ids=lambda path: path.name,
)
def test_extract_poker_table_values(fixture_path: Path) -> None:
    """Verify my_money, pot, and call extraction against filename-encoded expectations."""
    expected = parse_fixture_filename(fixture_path)
    image = cv.imread(str(fixture_path), cv.IMREAD_UNCHANGED)
    assert image is not None, f"Failed to load fixture image: {fixture_path}"

    extractor = PokerTableExtractor(
        error_recorder=ErrorRecorder(ERRORS_DIR / "test_failures"),
        debug=False,
    )
    state = extractor.extract_table_values(image)

    actual = (state.my_money, state.pot, state.call_amount)
    target = (expected.my_money, expected.pot, expected.call_amount)
    assert actual == target, (
        f"[{fixture_path.name}] Extracted (my_money, pot, call)={actual} != expected {target}. "
        f"Raw OCR={state.raw_ocr}"
    )
