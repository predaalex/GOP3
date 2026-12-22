"""Tests for Feature 01: Structured debug logging & FailureCapture screenshot preservation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from gop3.games.poker.v2.logging_utils import (
    COLOR_FAIL,
    COLOR_OK,
    FailureCapture,
    PokerV2Logger,
    ROIAnnotation,
    annotate_game_window,
)


def test_poker_v2_logger_writes_log_and_jsonl(tmp_path: Path) -> None:
    logger = PokerV2Logger(log_dir=tmp_path / "logs", debug=True, console=False, session_tag="unit")
    try:
        logger.log_ocr_read(
            stage="pot",
            roi_coords=((672, 281), (949, 350)),
            raw_detections=[("125,000", 0.98), ("i", 0.21)],
            chosen_text="125,000",
            parsed_value=125000,
            confidence=0.98,
            elapsed_ms=12.4,
        )
        logger.log_card_read(
            slot="left",
            card="As",
            rank="A",
            rank_score=0.94,
            suit="s",
            suit_score=0.91,
            threshold=0.50,
        )
        logger.log_seat_telemetry(
            seat_id=2,
            occupied=True,
            has_cards=True,
            card_score=0.83,
            is_dealer=True,
            name="007",
            stack=550000,
            street_bet=75000,
            action="RAISE",
        )
        logger.log_button_scan(
            button_name="call",
            template_name="poker_call_button.png",
            score=0.92,
            threshold=0.70,
            matched_box=((766, 847), (1100, 915)),
            click_point=(933, 881),
        )
        logger.log_click_action(
            button_name="call",
            window_xy=(933, 881),
            screen_xy=(1033, 981),
            verified=True,
            details="fold button disappeared",
        )
        logger.log_strategy_decision(
            {
                "mode": "cash_5max",
                "street": "PREFLOP",
                "position": "BTN",
                "hand": ["As", "Ks"],
                "action": "raise",
                "amount": 62500,
                "preset": "half_pot",
                "ev": 41250.5,
                "equity_win": np.float64(0.642),
                "preset_evs": {"fold": 0.0, "call": 18500.0, "half_pot": 41250.5},
            }
        )
    finally:
        logger.close()

    assert logger.log_file_path.is_file()
    log_text = logger.log_file_path.read_text(encoding="utf-8")
    assert "[OCR:pot] OK value=125000" in log_text
    assert "[CARD:left   ] As" in log_text
    assert "[SEAT:2 (D)]" in log_text
    assert "[BTN:call          ] FOUND score=0.920" in log_text
    assert "[CLICK:call        ] win=(933, 881)" in log_text
    assert "[DECISION] RAISE amount=62500 [half_pot]" in log_text

    assert logger.jsonl_file_path.is_file()
    lines = logger.jsonl_file_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event"] == "decision"
    assert record["action"] == "raise"
    assert record["preset"] == "half_pot"
    assert abs(record["equity_win"] - 0.642) < 1e-6


def test_failure_capture_saves_screenshots_annotations_and_metadata(tmp_path: Path) -> None:
    logger = PokerV2Logger(log_dir=tmp_path / "logs", debug=True, console=False)
    capture = FailureCapture(base_dir=tmp_path / "errors", category="poker_v2", logger=logger)

    dummy_window = np.full((942, 1624, 3), 40, dtype=np.uint8)
    roi_coords = ((672, 281), (949, 350))
    roi_crop = dummy_window[281:350, 672:949]
    preproc = np.full((69, 277), 255, dtype=np.uint8)
    post_click = np.full((942, 1624, 3), 80, dtype=np.uint8)

    try:
        b1 = capture.capture(
            stage="pot_ocr",
            error=ValueError("Unparseable OCR string '??'"),
            game_window_image=dummy_window,
            roi_crop=roi_crop,
            preprocessed_image=preproc,
            roi_coords=roi_coords,
            raw_text="??",
            annotations=[
                ROIAnnotation(label="my_money", coords=((860, 720), (1040, 770)), text="53,684", color=COLOR_OK),
                ROIAnnotation(label="pot", coords=roi_coords, text="??", color=COLOR_FAIL),
            ],
            points=[("attempted_click", (933, 881), COLOR_FAIL)],
            extra_images={"post_click_window": post_click},
            extra={"confidence": np.float32(0.19), "detections": [("??", 0.19)]},
        )
        b2 = capture.capture(
            stage="pot_ocr",
            error="Second failure never overwrites first",
            game_window_image=dummy_window,
            roi_coords=roi_coords,
            raw_text="",
        )
    finally:
        logger.close()

    assert b1 != b2
    assert (b1 / "game_window.png").is_file()
    assert (b1 / "roi_crop.png").is_file()
    assert (b1 / "preprocessed.png").is_file()
    assert (b1 / "annotated_window.png").is_file()
    assert (b1 / "post_click_window.png").is_file()
    assert (b1 / "metadata.json").is_file()

    meta = json.loads((b1 / "metadata.json").read_text(encoding="utf-8"))
    assert meta["category"] == "poker_v2"
    assert meta["stage"] == "pot_ocr"
    assert meta["raw_text"] == "??"
    assert "annotated_window.png" in meta["files"]
    assert "post_click_window.png" in meta["files"]
    assert "traceback" in meta["extra"]
    assert abs(meta["extra"]["confidence"] - 0.19) < 1e-4

    ann_img = cv.imread(str(b1 / "annotated_window.png"))
    assert ann_img is not None and ann_img.shape == (942, 1624, 3)
    # Verify drawing actually modified pixels relative to uniform 40 background
    assert int(ann_img.max()) > 40


def test_annotate_game_window_handles_grayscale_input() -> None:
    gray = np.zeros((200, 300), dtype=np.uint8)
    out = annotate_game_window(
        gray,
        annotations=[ROIAnnotation(label="box", coords=((10, 10), (120, 80)), text="100k")],
        points=[("btn", (150, 100), COLOR_OK)],
    )
    assert out.shape == (200, 300, 3)
    assert int(out.max()) > 0


def test_annotate_game_window_label_position_below() -> None:
    canvas = np.full((200, 300, 3), 80, dtype=np.uint8)
    out = annotate_game_window(
        canvas,
        annotations=[
            ROIAnnotation(
                label="S2_act",
                coords=((50, 60), (150, 100)),
                text="CALL",
                color=COLOR_OK,
                label_position="below",
            )
        ],
    )
    # Above the box (y < 58) must stay untouched (uniform 80)
    assert np.all(out[0:57, 40:200] == 80)
    # Below the box (y > 102) must contain the drawn label background/text
    assert not np.all(out[103:130, 50:180] == 80)
