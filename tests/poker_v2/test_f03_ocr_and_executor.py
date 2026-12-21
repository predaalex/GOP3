"""Tests for Feature 03: Precision OCR v2 & Verified Button Click Executor v2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2 as cv
import numpy as np
import pytest

from gop3.config import PROJECT_ROOT
from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.executor_v2 import ButtonScanner, PokerActionExecutorV2
from gop3.games.poker.v2.logging_utils import FailureCapture, PokerV2Logger
from gop3.games.poker.v2.ocr_v2 import (
    PokerOCRV2,
    _merge_adjacent_chip_tokens,
    _pick_best_scored_detection,
)
from tests.test_poker_extraction import discover_poker_fixtures, parse_fixture_filename

BUTTON_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "poker_buttons"


@pytest.fixture(scope="module")
def shared_ocr() -> PokerOCRV2:
    """Share one GPU EasyOCR Reader across all fixture assertions in this module."""
    return PokerOCRV2()


@pytest.mark.parametrize(
    "fixture_path",
    discover_poker_fixtures(),
    ids=lambda p: p.name,
)
def test_ocr_v2_matches_all_poker_table_fixtures(fixture_path: Path, shared_ocr: PokerOCRV2, tmp_path: Path) -> None:
    expected = parse_fixture_filename(fixture_path)
    image = cv.imread(str(fixture_path), cv.IMREAD_UNCHANGED)
    assert image is not None

    logger = PokerV2Logger(log_dir=tmp_path / "logs", debug=True, console=False)
    ocr = PokerOCRV2(reader=shared_ocr.reader, logger=logger)
    try:
        mm = ocr.extract_my_money(image)
        pot = ocr.extract_pot(image)
        call = ocr.extract_call(image, known_my_money=mm.value if isinstance(mm.value, int) else None)
    finally:
        logger.close()

    assert (mm.value, pot.value, call.value) == (expected.my_money, expected.pot, expected.call_amount)
    assert mm.confidence > 0.4
    assert pot.confidence > 0.4


@dataclass
class DummyWindow:
    left: int = 100
    top: int = 50
    width: int = 1624
    height: int = 942


def test_button_scanner_finds_true_centers_and_executor_verifies_clicks(tmp_path: Path) -> None:
    fixture_img = cv.imread(str(BUTTON_FIXTURES_DIR / "raise_1797357121529.png"))
    assert fixture_img is not None
    blank_after_turn = np.zeros_like(fixture_img)

    logger = PokerV2Logger(log_dir=tmp_path / "logs", debug=True, console=False)
    capture = FailureCapture(base_dir=tmp_path / "errors", logger=logger)
    scanner = ButtonScanner(logger=logger)

    fold_match = scanner.scan(fixture_img, "fold")
    call_match = scanner.scan(fixture_img, "call")
    raise_match = scanner.scan(fixture_img, "raise")
    assert fold_match.found and fold_match.center is not None
    assert call_match.found and call_match.center is not None
    assert raise_match.found and raise_match.center is not None

    # 1) Successful CALL click where next frame has no fold button -> verified=True, no error bundle
    clicked_points: List[Point] = []  # type: ignore[name-defined]
    frames = [blank_after_turn]
    executor = PokerActionExecutorV2(
        scanner=scanner,
        logger=logger,
        failure_capture=capture,
        grab_fn=lambda _w: frames[0],
        click_fn=lambda _w, pt: clicked_points.append(pt),
        sleep_fn=lambda _s: None,
        jitter=False,
    )
    report_ok = executor.execute(
        DummyWindow(),
        GameAction(PokerAction.CALL, amount=3200, raise_to=3200),
        initial_frame=fixture_img,
    )
    assert report_ok.succeeded is True
    assert report_ok.verified_turn_complete is True
    assert report_ok.error_bundle is None
    assert len(clicked_points) == 1
    assert clicked_points[0] == call_match.center

    # 2) Missing CHECK button on a facing-bet screen -> captures annotated failure bundle automatically!
    report_fail = executor.execute(
        DummyWindow(),
        GameAction(PokerAction.CHECK),
        initial_frame=fixture_img,
    )
    logger.close()

    assert report_fail.succeeded is False
    assert report_fail.verified_turn_complete is False
    assert report_fail.error_bundle is not None
    assert (report_fail.error_bundle / "game_window.png").is_file()
    assert (report_fail.error_bundle / "metadata.json").is_file()


def test_executor_all_in_and_raise_preset_flows_with_confirm(tmp_path: Path) -> None:
    """Verify multi-step drawer -> preset -> confirm sequence without overwriting success flags."""
    fixture_img = cv.imread(str(BUTTON_FIXTURES_DIR / "raise_1797357121529.png"))
    assert fixture_img is not None

    # Build a synthetic drawer frame containing raise_12 + fold, then confirm + fold, then empty table
    drawer_frame = fixture_img.copy()
    tpl_12 = cv.imread(str(PROJECT_ROOT / "resources" / "poker_raise_12.png"))
    assert tpl_12 is not None
    h12, w12 = tpl_12.shape[:2]
    drawer_frame[700 : 700 + h12, 1200 : 1200 + w12] = tpl_12

    confirm_frame = fixture_img.copy()
    tpl_conf = cv.imread(str(PROJECT_ROOT / "resources" / "poker_confirm_button.png"))
    assert tpl_conf is not None
    hc, wc = tpl_conf.shape[:2]
    confirm_frame[830 : 830 + hc, 1180 : 1180 + wc] = tpl_conf

    done_frame = np.zeros_like(fixture_img)
    frame_queue = [drawer_frame, confirm_frame, done_frame]

    def _next_frame(_w) -> np.ndarray:
        return frame_queue.pop(0) if len(frame_queue) > 1 else frame_queue[0]

    clicks: List[Tuple[int, int]] = []
    executor = PokerActionExecutorV2(
        grab_fn=_next_frame,
        click_fn=lambda _w, pt: clicks.append(pt),
        sleep_fn=lambda _s: None,
        jitter=False,
    )
    report = executor.execute(
        DummyWindow(),
        GameAction(PokerAction.RAISE, amount=4800, raise_to=8000, raise_preset="half_pot"),
        initial_frame=fixture_img,
    )
    assert report.succeeded is True
    assert report.verified_turn_complete is True
    assert [name for name, _ in report.clicks] == ["raise", "raise_12", "confirm"]


def test_merge_adjacent_chip_tokens_recombines_split_thousands() -> None:
    def _box(x1: int, x2: int, y1: int = 26, y2: int = 78):
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    # 1) Exact seat1_39600 split overlapping pair
    split_39600 = [
        (_box(16, 100), "39", 1.0),
        (_box(94, 218), "600", 1.0),
    ]
    merged_39600 = _merge_adjacent_chip_tokens(split_39600)
    assert merged_39600 == [("39,600", 1.0)]

    # 2) 3-part million split
    split_million = [
        (_box(10, 40), "1", 0.99),
        (_box(44, 130), "439", 0.98),
        (_box(134, 220), "192", 0.99),
    ]
    merged_million = _merge_adjacent_chip_tokens(split_million)
    assert merged_million == [("1,439,192", 0.98)]

    # 3) Non-thousands / low-confidence garbage must NOT be merged
    garbage = [
        (_box(16, 100), "39", 0.99),
        (_box(104, 130), "1", 0.40),
    ]
    assert _merge_adjacent_chip_tokens(garbage) == [("39", 0.99), ("1", 0.40)]

    # 4) Ultra-low-confidence noise box between '400' and '000' must be dropped before merging
    with_noise = [
        (_box(10, 90), "400", 1.0),
        (_box(92, 102), "1", 0.08),
        (_box(112, 200), "000", 1.0),
    ]
    assert _merge_adjacent_chip_tokens(with_noise) == [("400,000", 1.0)]

    # 5) High-confidence short token ('0', 1.0) must beat low-confidence longer noise ('374', 0.02)
    assert _pick_best_scored_detection([("374", 0.02), ("0", 1.0)]) == ("0", 1.0)
