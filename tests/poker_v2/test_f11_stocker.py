"""Tests for Profit Stocking ('Auto-Ratchet Table Switcher') 4-click flow and EV-preserving exit timing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2 as cv
import numpy as np

from gop3.config import PROJECT_ROOT
from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.board_texture import analyze_board_and_hand
from gop3.games.poker.v2.equity import EquityEstimate
from gop3.games.poker.v2.executor_v2 import ButtonScanner
from gop3.games.poker.v2.logging_utils import FailureCapture, PokerV2Logger
from gop3.games.poker.v2.state import Position, RichTableState
from gop3.games.poker.v2.stocker import TableStocker
from gop3.games.poker.v2.strategy_v2 import StrategyDecisionV2


@dataclass
class DummyWindow:
    left: int = 0
    top: int = 0
    width: int = 1624
    height: int = 942


def _dummy_decision(action: PokerAction, hand: List[str], board: List[str]) -> StrategyDecisionV2:
    return StrategyDecisionV2(
        game_action=GameAction(action=action, amount=0),
        best_ev=0.0 if action == PokerAction.FOLD else 15000.0,
        ev_check_or_call=0.0,
        preset_evs={"fold": 0.0},
        raw_equity=EquityEstimate(0.5, 0.0, 0.0, 0.5, "test", 100, 1.0),
        realization_factor=1.0,
        realized_equity=0.5,
        board_analysis=analyze_board_and_hand(hand, board),
    )


def test_settings_button_clicks_three_dots_not_exit_door_on_real_fixture() -> None:
    """Verify `settings` template scan on a real GOP3 table screenshot targets the three dots (x_offset=34)."""
    img = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "1177942_125k_62500.png"))
    assert img is not None

    scanner = ButtonScanner()
    m = scanner.scan(img, "settings", threshold=0.68)
    assert m.found is True
    assert m.matched_box is not None and m.center is not None
    # Matched top-left is (1462, 33); three dots sit at ~(1496, 63), NOT center (1534, 65) or exit door (1570, 65)!
    (x1, y1), (x2, _y2) = m.matched_box
    assert m.center == (x1 + 34, y1 + 30)
    assert m.center[0] < (x1 + x2) // 2


def test_stocker_locks_hand1_buyin_plays_monsters_and_executes_4_click_switch(tmp_path: Path) -> None:
    logger = PokerV2Logger(log_dir=tmp_path / "logs", debug=True, console=False)
    capture = FailureCapture(base_dir=tmp_path / "errors", logger=logger)
    stocker = TableStocker(
        enabled=True,
        multiplier=2.0,  # e.g. 40k -> 80k double-up test
        logger=logger,
        failure_capture=capture,
        sleep_fn=lambda _s: None,
        post_play_delay=0.0,
        jitter=False,
    )

    # Hand 1: Hero sat with 40,000 and posted BB = 2,000 (my_money=38,000, hero_street_bet=2,000) -> baseline = 40,000!
    s_h1 = RichTableState(
        my_money=38_000,
        hero_street_bet=2_000,
        pot=4_000,
        call_amount=2_000,
        hand=["7c", "2d"],
        board=["", "", "", "", ""],
        hero_position=Position.BB,
    )
    trig, reason = stocker.observe_and_check_trigger(s_h1, _dummy_decision(PokerAction.FOLD, s_h1.hand, s_h1.board))
    assert trig is False and reason == "baseline_initialized"
    assert stocker.baseline_buyin == 40_000
    assert stocker.target_stack == 80_000

    # Hand 5: Hero doubled up to 85,000 (>= 80,000 target!), BUT was just dealt Pocket Aces (RAISE)!
    # Stocker MUST let Hero play Pocket Aces first instead of forfeiting +EV!
    s_aa = RichTableState(
        my_money=85_000,
        pot=3_000,
        call_amount=2_000,
        hand=["As", "Ah"],
        board=["", "", "", "", ""],
        hero_position=Position.BTN,
    )
    trig_aa, reason_aa = stocker.observe_and_check_trigger(s_aa, _dummy_decision(PokerAction.RAISE, s_aa.hand, s_aa.board))
    assert trig_aa is False
    assert "playing_live_hand_first" in reason_aa

    # Weak preflop CHECK (even 7c 2d!) must NOT switch and forfeit posted blinds!
    s_chk = RichTableState(
        my_money=85_000,
        pot=3_000,
        call_amount=0,
        hand=["7c", "2d"],
        board=["", "", "", "", ""],
        hero_position=Position.BB,
    )
    trig_chk, reason_chk = stocker.observe_and_check_trigger(s_chk, _dummy_decision(PokerAction.CHECK, s_chk.hand, s_chk.board))
    assert trig_chk is False
    assert "playing_live_hand_first" in reason_chk

    # Postflop FOLD (e.g. Hero folds flop with 95,000 >= 80,000) -> SWITCH right after folding out!
    s_flop = RichTableState(
        my_money=95_000,
        pot=20_000,
        call_amount=15_000,
        hand=["7c", "2d"],
        board=["Kd", "Qs", "Jh", "", ""],
    )
    trig_flop, reason_flop = stocker.observe_and_check_trigger(s_flop, _dummy_decision(PokerAction.FOLD, s_flop.hand, s_flop.board))
    assert trig_flop is True
    assert "post_fold_exit" in reason_flop

    # Hand 6 Preflop: Hero now has 104,000 and holds 9c 3d (FOLD) -> SWITCH right after folding out!
    s_fold = RichTableState(
        my_money=104_000,
        pot=3_000,
        call_amount=2_000,
        hand=["9c", "3d"],
        board=["", "", "", "", ""],
    )
    trig_now, reason_now = stocker.observe_and_check_trigger(s_fold, _dummy_decision(PokerAction.FOLD, s_fold.hand, s_fold.board))
    assert trig_now is True
    assert "post_fold_exit" in reason_now

    # Build 4 sequential screen frames pasting real GOP3 button templates (`settings` -> `leave` -> `switch_table` -> `play`)
    base_table = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "1177942_125k_62500.png"))
    assert base_table is not None

    def _frame_with_template(tpl_filename: str, y: int, x: int) -> np.ndarray:
        canvas = np.zeros_like(base_table)
        tpl = cv.imread(str(PROJECT_ROOT / "resources" / tpl_filename))
        assert tpl is not None, f"Missing template {tpl_filename}"
        th, tw = tpl.shape[:2]
        canvas[y : y + th, x : x + tw] = tpl
        return canvas

    f_leave = _frame_with_template("leave_button.png", 110, 1410)
    f_switch = _frame_with_template("switch_table_button.png", 520, 580)
    f_play = _frame_with_template("play_button.png", 620, 660)
    sequence = [f_leave, f_switch, f_play]

    clicks: List[Tuple[int, int]] = []
    stocker.grab_fn = lambda _w: sequence.pop(0) if len(sequence) > 1 else sequence[0]
    stocker.click_fn = lambda _w, pt: clicks.append(pt)

    report = stocker.execute_table_switch(DummyWindow(), current_wealth=104_000, initial_frame=base_table)
    assert report.succeeded is True
    assert [step for step, _ in report.clicks] == ["settings", "leave", "switch_table", "play"]
    assert report.stashed_profit == 64_000
    assert stocker.tables_switched == 1
    assert stocker.total_stashed_profit == 64_000
    # Baseline resets to None so Hand #1 at the new table re-locks the fresh 40,000 buy-in!
    assert stocker.baseline_buyin is None

    # Test timeout FailureCapture when a transition screen fails to show `switch_table_button.png`
    clock_val = [0.0]

    def _advancing_sleep(dt: float) -> None:
        clock_val[0] += dt

    stocker_fail = TableStocker(
        enabled=True,
        multiplier=2.0,
        fixed_buyin=40_000,
        logger=logger,
        failure_capture=capture,
        grab_fn=lambda _w: np.zeros_like(base_table),
        click_fn=lambda _w, pt: None,
        sleep_fn=_advancing_sleep,
        clock_fn=lambda: clock_val[0],
        step_timeout=1.0,
        jitter=False,
    )
    fail_rep = stocker_fail.execute_table_switch(DummyWindow(), current_wealth=85_000, initial_frame=base_table)
    logger.close()

    assert fail_rep.succeeded is False
    assert fail_rep.failed_step == "leave"
    assert fail_rep.error_bundle is not None
    assert (fail_rep.error_bundle / "game_window.png").is_file()
    assert (fail_rep.error_bundle / "metadata.json").is_file()


def test_session_v2_folds_first_then_switches_table_after_fold_verified(tmp_path: Path) -> None:
    """End-to-end check: when armed on a FOLD turn, runner clicks FOLD FIRST, verifies turn exit, then switches tables."""
    from unittest.mock import patch

    from gop3.games.poker.v2.runner_v2 import PokerBotSessionV2

    # 1177942_125k_62500.png: Hero has 2s Qc (1,177,942 chips >= 80,000 target) facing 62,500 raise -> Strategy v2 FOLDs
    base_table = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "1177942_125k_62500.png"))
    assert base_table is not None

    def _frame_with_template(tpl_filename: str, y: int, x: int) -> np.ndarray:
        canvas = np.zeros_like(base_table)
        tpl = cv.imread(str(PROJECT_ROOT / "resources" / tpl_filename))
        assert tpl is not None
        th, tw = tpl.shape[:2]
        canvas[y : y + th, x : x + tw] = tpl
        return canvas

    # Post-fold frame still shows the three-dots `settings` icon (no FOLD button -> fold verified!)
    f_post_fold = _frame_with_template("settings_button.png", 33, 1462)
    f_leave = _frame_with_template("leave_button.png", 110, 1410)
    f_switch = _frame_with_template("switch_table_button.png", 520, 580)
    f_play = _frame_with_template("play_button.png", 620, 660)
    frame_queue = [f_post_fold, f_post_fold, f_leave, f_switch, f_play]

    clicked_points: List[Tuple[int, int]] = []
    click_labels: List[str] = []

    def _next_frame(_w) -> np.ndarray:
        return frame_queue.pop(0) if len(frame_queue) > 1 else frame_queue[0]

    def _record_click(_w, pt: Tuple[int, int]) -> None:
        clicked_points.append(pt)
        if pt[1] > 800:
            click_labels.append("fold")
        elif pt[1] < 90:
            click_labels.append("settings")
        elif pt[1] < 250:
            click_labels.append("leave")
        elif pt[1] < 600:
            click_labels.append("switch_table")
        else:
            click_labels.append("play")

    session = PokerBotSessionV2(
        mode="cash_5max",
        debug=True,
        debug_turns=True,
        dry_run=False,
        equity_samples=1_500,
        stock_enabled=True,
        stock_multiplier=2.0,
        stock_buyin=40_000,
        log_dir=tmp_path / "logs",
        errors_dir=tmp_path / "errors",
        hud_db_path=tmp_path / "hud.json",
        grab_fn=_next_frame,
        click_fn=_record_click,
        console_log=False,
    )
    session.executor.sleep_fn = lambda _s: None
    session.executor.jitter = False
    session.stocker.sleep_fn = lambda _s: None
    session.stocker.post_play_delay = 0.0
    session.stocker.jitter = False

    fake_state_fold = RichTableState(
        my_money=1_177_942,
        pot=125_000,
        call_amount=62_500,
        hand=["2s", "Qc"],
        board=["", "", "", "", ""],
        opponents=4,
        hero_position=Position.BB,
        inferred_bb=12_500,
        min_raise=62_500,
    )
    try:
        with patch.object(session.telemetry, "extract_full_state", return_value=fake_state_fold):
            outcome = session.step_frame(DummyWindow(), base_table)
    finally:
        session.close()

    assert outcome is not None
    assert click_labels == ["fold", "settings", "leave", "switch_table", "play"]
    assert session.last_stock_report is not None
    assert session.last_stock_report.succeeded is True
    assert session.last_stock_report.stashed_profit == 1_177_942 - 40_000
