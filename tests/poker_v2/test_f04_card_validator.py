"""Tests for Feature 04: Card Classifier v2, 2D Mini-Card Cross-Check & GOP3 Hand-Rank Sanity Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2 as cv
import pytest

from gop3.config import PROJECT_ROOT
from gop3.games.poker.v2.card_validator import (
    PokerCardValidatorV2,
    compute_made_hand_category,
    normalize_hand_rank_badge,
)
from gop3.games.poker.v2.logging_utils import FailureCapture, PokerV2Logger
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2

TABLE_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "poker_table"
BUTTON_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "poker_buttons"

# Ground-truth visual cards & GOP3 hand-rank badge verified directly from every fixture screenshot!
EXPECTED_CARDS_AND_BADGE: Dict[str, Tuple[List[str], List[str], str]] = {
    "1177942_125k_62500.png": (["2s", "Qc"], ["", "", "", "", ""], "HIGH CARD"),
    "1400000_1000000_0__1M.png": (["6h", "Jc"], ["Qd", "5d", "Ks", "", ""], "HIGH CARD"),
    "20400_62400_20400.png": (["8h", "Ac"], ["Th", "9h", "6c", "", ""], "HIGH CARD"),
    "2450000_250000_0.png": (["Ah", "As"], ["7c", "Js", "Kh", "", ""], "PAIR"),
    "3051478_400000_0.png": (["As", "Th"], ["8c", "6h", "3s", "3d", ""], "PAIR"),
    "53684_9600_7200.png": (["Qc", "2c"], ["", "", "", "", ""], "HIGH CARD"),
    "57728_2000_800.png": (["7c", "9s"], ["", "", "", "", ""], "HIGH CARD"),
    "980000_40000_0__first.png": (["6h", "Ac"], ["", "", "", "", ""], "HIGH CARD"),
    "raise_1797357121529.png": (["7c", "9c"], ["", "", "", "", ""], "HIGH CARD"),
}


@pytest.fixture(scope="module")
def shared_ocr() -> PokerOCRV2:
    return PokerOCRV2()


@pytest.mark.parametrize("filename,expected", list(EXPECTED_CARDS_AND_BADGE.items()))
def test_card_validator_v2_reads_exact_ranks_suits_and_badge_on_all_fixtures(
    filename: str,
    expected: Tuple[List[str], List[str], str],
    shared_ocr: PokerOCRV2,
    tmp_path: Path,
) -> None:
    path = TABLE_FIXTURES_DIR / filename
    if not path.is_file():
        path = BUTTON_FIXTURES_DIR / filename
    img = cv.imread(str(path))
    assert img is not None

    logger = PokerV2Logger(log_dir=tmp_path / "logs", debug=True, console=False)
    validator = PokerCardValidatorV2(ocr=shared_ocr, logger=logger)
    try:
        report = validator.extract_and_validate(img, check_hand_rank_badge=True, record_on_failure=False)
    finally:
        logger.close()

    exp_hand, exp_board, exp_badge = expected
    assert report.hand == exp_hand, f"{filename}: got hand={report.hand}, expected={exp_hand}"
    assert report.board == exp_board, f"{filename}: got board={report.board}, expected={exp_board}"
    assert report.is_valid, f"{filename}: unexpected validation errors={report.errors}"
    assert report.warnings == [], f"{filename}: unexpected mini-card warnings={report.warnings}"
    assert report.computed_hand_rank == exp_badge
    if report.displayed_hand_rank:
        assert report.displayed_hand_rank == exp_badge
        assert report.hand_rank_matches is True


def test_made_hand_category_and_failure_capture_on_corrupted_frame(shared_ocr: PokerOCRV2, tmp_path: Path) -> None:
    assert compute_made_hand_category(["As", "Ks", "Qs", "Js", "Ts"]) == "ROYAL FLUSH"
    assert compute_made_hand_category(["9h", "8h", "7h", "6h", "5h", "Kc"]) == "STRAIGHT FLUSH"
    assert compute_made_hand_category(["7c", "7d", "7h", "7s", "Ah"]) == "FOUR OF A KIND"
    assert compute_made_hand_category(["Kc", "Kd", "Kh", "2s", "2d"]) == "FULL HOUSE"
    assert compute_made_hand_category(["Ah", "9h", "4h", "3h", "2h", "Ks"]) == "FLUSH"
    assert compute_made_hand_category(["Ac", "2d", "3h", "4s", "5c"]) == "STRAIGHT"
    assert compute_made_hand_category(["8c", "8d", "8h", "Ks", "2d"]) == "THREE OF A KIND"
    assert compute_made_hand_category(["Ac", "Ad", "3s", "3d", "8c"]) == "TWO PAIR"
    assert compute_made_hand_category(["As", "Th", "8c", "6h", "3s", "3d"]) == "PAIR"
    assert compute_made_hand_category(["2s", "Qc"]) == "HIGH CARD"
    assert normalize_hand_rank_badge("  HIGH  CARD ") == "HIGH CARD"

    # Corrupt hero cards (paint black rectangle over left_card) -> must fail validation & save ErrorRecorder bundle!
    img = cv.imread(str(TABLE_FIXTURES_DIR / "3051478_400000_0.png"))
    assert img is not None
    corrupted = img.copy()
    corrupted[555:655, 740:820] = 0

    capture = FailureCapture(base_dir=tmp_path / "errors")
    validator = PokerCardValidatorV2(ocr=shared_ocr, failure_capture=capture)
    report = validator.extract_and_validate(corrupted, record_on_failure=True)
    assert not report.is_valid
    bundles = list((tmp_path / "errors").rglob("metadata.json"))
    assert len(bundles) == 1
    assert (bundles[0].parent / "annotated_window.png").is_file()
