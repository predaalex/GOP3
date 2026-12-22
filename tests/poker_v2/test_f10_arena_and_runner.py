"""Tests for Feature 10: End-to-end PokerBotSessionV2 pipeline, fixture replay, and headless 5-Max Arena."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import pydirectinput
import pytest

from gop3.config import PROJECT_ROOT
from gop3.core.input import move_to_window_corner
from gop3.games.poker.action_executor import PokerAction
from gop3.games.poker.v2.arena import run_duplicate_arena_benchmark
from gop3.games.poker.v2.executor_v2 import ExecutionReport
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2
from gop3.games.poker.v2.replay_fixtures import replay_fixtures
from gop3.games.poker.v2.runner_v2 import PokerBotSessionV2


@dataclass
class DummyWindow:
    left: int = 0
    top: int = 0
    width: int = 1624
    height: int = 942


@pytest.fixture(scope="module")
def shared_ocr() -> PokerOCRV2:
    return PokerOCRV2()


def test_end_to_end_session_v2_dry_run_and_exception_screenshot_preservation(
    shared_ocr: PokerOCRV2,
    tmp_path: Path,
) -> None:
    # Real GOP3 turn frame where FOLD, CALL 3,200, and RAISE are visible and Hero holds 7c 9c
    frame = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_buttons" / "raise_1797357121529.png"))
    assert frame is not None

    session = PokerBotSessionV2(
        mode="cash_5max",
        debug=True,
        dry_run=True,
        equity_samples=2_000,
        log_dir=tmp_path / "logs",
        errors_dir=tmp_path / "errors",
        hud_db_path=tmp_path / "hud.json",
        ocr=PokerOCRV2(reader=shared_ocr.reader),
        console_log=False,
    )
    try:
        # 1) Non-turn frame (e.g. 1M pre-action checkbox frame where FOLD button is not visible) -> returns None
        not_my_turn = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "1400000_1000000_0__1M.png"))
        assert not_my_turn is not None
        assert session.step_frame(DummyWindow(), not_my_turn) is None

        # 2) Active turn frame -> extracts telemetry, logs decision + JSONL, runs dry-run click check
        outcome = session.step_frame(DummyWindow(), frame)
        assert outcome is not None
        state, decision, exec_report = outcome
        assert state.hand == ["7c", "9c"]
        assert decision.game_action.action in (PokerAction.FOLD, PokerAction.CALL, PokerAction.RAISE)
        assert exec_report.dry_run is True
        assert exec_report.succeeded is True
    finally:
        session.close()

    assert session.logger.log_file_path.is_file()
    assert session.logger.jsonl_file_path.is_file()
    assert (tmp_path / "hud.json").is_file()


def test_replay_fixtures_runs_cleanly_across_screenshots() -> None:
    sample_paths = [
        PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "1177942_125k_62500.png",
        PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "20400_62400_20400.png",
        PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "3051478_400000_0.png",
    ]
    rows = replay_fixtures(sample_paths, debug=False, equity_samples=1_500)
    assert len(rows) == 3
    # Verify v2 fixed the swapped suits, missing 10h, and 3d->8d misread!
    assert "2s/Qc" in rows[0].v2_cards
    assert "Th 9h 6c" in rows[1].v2_cards
    assert "8c 6h 3s 3d" in rows[2].v2_cards


def test_headless_5max_arena_v2_outperforms_v1() -> None:
    res = run_duplicate_arena_benchmark(
        hands=120,
        bb=10_000,
        equity_samples=400,
        seed=42,
    )
    assert res.hands_played == 120
    # Strategy v2 must achieve a positive bb/100 edge over broken raw-chip v1 on GOP3 Saloon stakes!
    assert res.v2_edge_bb_per_100 > 0.0, f"Expected v2 > v1, got {res}"


def test_debug_turns_saves_annotated_preview_and_decision_in_log_folder(
    shared_ocr: PokerOCRV2,
    tmp_path: Path,
) -> None:
    frame = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_buttons" / "raise_1797357121529.png"))
    assert frame is not None

    session = PokerBotSessionV2(
        mode="cash_5max",
        debug=True,
        debug_turns=True,
        dry_run=True,
        equity_samples=1_000,
        log_dir=tmp_path / "logs",
        errors_dir=tmp_path / "errors",
        hud_db_path=tmp_path / "hud.json",
        ocr=PokerOCRV2(reader=shared_ocr.reader),
        console_log=False,
    )
    try:
        # 1) Valid turn frame -> saves acted bundle under logs/<YYYY-MM-DD>/turns_<session_id>/
        outcome = session.step_frame(DummyWindow(), frame)
        assert outcome is not None
        acted_dir = session.last_turn_debug_dir
        assert acted_dir is not None
        assert acted_dir.parent == session.turns_debug_dir
        assert session.turns_debug_dir.parent == session.logger.log_file_path.parent
        assert (acted_dir / "fixture.png").is_file()
        assert (acted_dir / "annotated_preview.png").is_file()
        assert (acted_dir / "fixture.json").is_file()

        acted_data = json.loads((acted_dir / "fixture.json").read_text(encoding="utf-8"))
        assert acted_data["hand"] == ["7c", "9c"]
        assert "fold" in acted_data["visible_buttons"]
        assert isinstance(acted_data["occupied_seats"], list)
        assert acted_data["decision"]["status"] == "acted"
        assert "action" in acted_data["decision"]
        assert "ev" in acted_data["decision"]
        assert "preset_evs" in acted_data["decision"]
        assert acted_data["decision"]["execution"]["dry_run"] is True

        # 2) Corrupted card frame (fold button still visible, left card blacked out) -> saves skipped_invalid bundle
        corrupted = frame.copy()
        corrupted[555:655, 740:820] = 0
        assert session.step_frame(DummyWindow(), corrupted) is None
        skip_dir = session.last_turn_debug_dir
        assert skip_dir is not None and skip_dir != acted_dir
        assert (skip_dir / "fixture.png").is_file()
        assert (skip_dir / "annotated_preview.png").is_file()
        assert (skip_dir / "fixture.json").is_file()

        skip_data = json.loads((skip_dir / "fixture.json").read_text(encoding="utf-8"))
        assert skip_data["decision"]["status"] == "skipped_invalid"
        assert len(skip_data["decision"]["validation_errors"]) > 0
    finally:
        session.close()


def test_runner_v2_pauses_on_failsafe_without_error_bundle_spam(
    shared_ocr: PokerOCRV2,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_buttons" / "raise_1797357121529.png"))
    assert frame is not None

    errors_dir = tmp_path / "errors"
    session = PokerBotSessionV2(
        mode="cash_5max",
        debug=True,
        dry_run=False,
        equity_samples=1_000,
        log_dir=tmp_path / "logs",
        errors_dir=errors_dir,
        hud_db_path=tmp_path / "hud.json",
        ocr=PokerOCRV2(reader=shared_ocr.reader),
        console_log=False,
    )
    try:
        def _raise_failsafe(*_args, **_kwargs):
            raise pydirectinput.FailSafeException("corner")

        monkeypatch.setattr(session.executor, "execute", _raise_failsafe)

        # Two consecutive frames while cursor is at (0, 0) -> pause cleanly, zero error bundles, one warning
        assert session.step_frame(DummyWindow(), frame) is None
        assert session._failsafe_paused is True
        assert session.step_frame(DummyWindow(), frame) is None
        assert session._failsafe_paused is True
        assert not errors_dir.exists() or not any(errors_dir.rglob("metadata.json"))

        log_text = session.logger.log_file_path.read_text(encoding="utf-8")
        assert log_text.count("[FAILSAFE] Mouse cursor is at (0, 0)") == 1

        # Cursor moves away -> next successful execute clears pause and returns outcome
        def _ok_execute(_window, game_action, **_kwargs):
            return ExecutionReport(
                action=game_action.action,
                preset=None,
                succeeded=True,
                verified_turn_complete=True,
            )

        monkeypatch.setattr(session.executor, "execute", _ok_execute)
        outcome = session.step_frame(DummyWindow(), frame)
        assert outcome is not None
        assert session._failsafe_paused is False

        log_text = session.logger.log_file_path.read_text(encoding="utf-8")
        assert "[FAILSAFE] Mouse moved away from (0, 0)" in log_text
    finally:
        session.close()


def test_move_to_window_corner_stays_away_from_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    moved: list[tuple[int, int]] = []
    monkeypatch.setattr(pydirectinput, "moveTo", lambda x, y: moved.append((x, y)))

    move_to_window_corner(DummyWindow(left=-1, top=6))
    assert len(moved) == 1
    assert moved[0][0] >= 40
    assert moved[0][1] >= 40
