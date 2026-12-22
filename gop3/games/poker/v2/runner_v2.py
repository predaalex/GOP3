"""Live Poker v2 runner session: telemetry, bankroll PnL tracking, Strategy v2, verified clicks, profit stocking, stop-loss, and F9 sidecar capture."""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional

import numpy as np
import pydirectinput

from gop3.config import AppConfig, ERRORS_DIR
from gop3.core.capture import find_game_window, grab_window_bgr
from gop3.core.errors import ErrorRecorder
from gop3.core.input import move_to_window_corner
from gop3.games.poker.runner import (
    LOOP_SLEEP_SECONDS,
    MAX_SNAPSHOTS,
    _save_example_frame,
    _save_manual_snapshot,
    _sleep_with_hotkey,
    _start_hotkey_listener,
)
from gop3.games.poker.v2.card_validator import PokerCardValidatorV2
from gop3.games.poker.v2.executor_v2 import ButtonScanner, ExecutionReport, PokerActionExecutorV2
from gop3.games.poker.v2.fixture_tools import capture_f9_fixture_bundle, save_turn_debug_bundle
from gop3.games.poker.v2.logging_utils import ERRORS_DIR as V2_ERRORS_DIR, LOGS_V2_DIR, FailureCapture, PokerV2Logger
from gop3.games.poker.v2.modes import GameMode, get_mode_profile
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2
from gop3.games.poker.v2.state import RichTableState
from gop3.games.poker.v2.stocker import DEFAULT_STOCK_MULTIPLIER, StockSwitchReport, TableStocker
from gop3.games.poker.v2.strategy_v2 import PokerStrategyEngineV2, StrategyDecisionV2
from gop3.games.poker.v2.telemetry import PokerTelemetryExtractorV2
from gop3.games.poker.v2.tracker import HandTracker


class PokerBotSessionV2:
    """Testable single-step and continuous-loop controller for GOP3 Poker v2."""

    def __init__(
        self,
        *,
        config: Optional[AppConfig] = None,
        mode: GameMode | str = GameMode.CASH_5MAX,
        debug: bool = False,
        debug_turns: bool = False,
        dry_run: bool = False,
        save_examples: bool = False,
        equity_samples: int = 6_000,
        stock_enabled: bool = False,
        stock_multiplier: float = DEFAULT_STOCK_MULTIPLIER,
        stock_buyin: Optional[int] = None,
        stock_immediate: bool = False,
        stop_loss_bi: float = 15.0,
        fixed_bb: Optional[int] = None,
        log_dir: Path = LOGS_V2_DIR,
        errors_dir: Path = V2_ERRORS_DIR,
        ocr: Optional[PokerOCRV2] = None,
        grab_fn: Callable[[object], np.ndarray] = grab_window_bgr,
        click_fn: Optional[Callable[[object, tuple[int, int]], None]] = None,
        console_log: bool = True,
    ) -> None:
        self.config = config or AppConfig()
        self.profile = get_mode_profile(mode)
        self.mode = self.profile.mode
        self.debug = debug
        self.debug_turns = debug_turns
        self.dry_run = dry_run
        self.save_examples = save_examples
        self.fixed_bb = fixed_bb
        self.stop_loss_bi = float(stop_loss_bi)
        self.stop_loss_triggered: bool = False
        self.stop_loss_reason: str = ""
        self.grab_fn = grab_fn
        self._turn_counter = 0
        self._failsafe_paused: bool = False
        self.last_turn_debug_dir: Optional[Path] = None

        self.logger = PokerV2Logger(
            log_dir=log_dir,
            debug=debug,
            console=console_log,
            session_tag=self.mode.value,
        )
        self.turns_debug_dir: Path = self.logger.log_file_path.parent / f"turns_{self.logger.session_id}"
        self.failure_capture = FailureCapture(
            base_dir=errors_dir,
            category="poker_v2",
            logger=self.logger,
        )
        self.ocr = ocr or PokerOCRV2(
            layout=self.config.poker,
            logger=self.logger,
            failure_capture=self.failure_capture,
        )
        self.card_validator = PokerCardValidatorV2(
            layout=self.config.poker,
            ocr=self.ocr,
            logger=self.logger,
            failure_capture=self.failure_capture,
        )
        self.telemetry = PokerTelemetryExtractorV2(
            layout=self.config.poker,
            ocr=self.ocr,
            card_validator=self.card_validator,
            logger=self.logger,
            failure_capture=self.failure_capture,
        )
        self.tracker = HandTracker(logger=self.logger, fixed_bb=fixed_bb)
        self.strategy = PokerStrategyEngineV2(
            equity_samples=equity_samples,
            logger=self.logger,
        )
        self.scanner = ButtonScanner(logger=self.logger)
        self.executor = PokerActionExecutorV2(
            scanner=self.scanner,
            logger=self.logger,
            failure_capture=self.failure_capture,
            grab_fn=grab_fn,
            click_fn=click_fn,
            dry_run=dry_run,
        )
        self.stocker = TableStocker(
            enabled=stock_enabled,
            multiplier=stock_multiplier,
            fixed_buyin=stock_buyin,
            immediate_on_target=stock_immediate,
            scanner=self.scanner,
            logger=self.logger,
            failure_capture=self.failure_capture,
            grab_fn=grab_fn,
            click_fn=click_fn,
            dry_run=dry_run,
        )
        self.last_stock_report: Optional[StockSwitchReport] = None

    def _maybe_save_turn_debug(
        self,
        frame: np.ndarray,
        state: RichTableState,
        *,
        status: str,
        action_label: str,
        decision: Optional[StrategyDecisionV2] = None,
        exec_report: Optional[ExecutionReport] = None,
        stock_report: Optional[StockSwitchReport] = None,
    ) -> None:
        if not self.debug_turns:
            return

        decision_info: Dict[str, Any] = {
            "status": status,
            "hand_id": self.tracker.hand_id,
            "turn_index": self._turn_counter,
            "validation_errors": list(state.validation_errors),
        }
        if decision is not None:
            decision_info.update(decision.to_log_summary(state))
            decision_info["description"] = decision.game_action.description
        if exec_report is not None:
            decision_info["execution"] = {
                "succeeded": exec_report.succeeded,
                "verified_turn_complete": exec_report.verified_turn_complete,
                "dry_run": exec_report.dry_run,
                "clicks": exec_report.clicks,
                "notes": exec_report.notes,
            }
        if stock_report is not None:
            decision_info["stock_switch"] = {
                "succeeded": stock_report.succeeded,
                "dry_run": stock_report.dry_run,
                "stashed_profit": stock_report.stashed_profit,
                "clicks": stock_report.clicks,
                "failed_step": stock_report.failed_step,
                "notes": stock_report.notes,
            }

        if decision is not None:
            banner = (
                f"T{self._turn_counter:03d} | {action_label.upper()} | "
                f"EV={decision.best_ev:.0f} | eq={decision.realized_equity:.1%}"
            )
        else:
            err_preview = ", ".join(state.validation_errors[:2]) or status
            banner = f"T{self._turn_counter:03d} | SKIPPED: {err_preview}"

        bundle_dir = save_turn_debug_bundle(
            frame,
            state=state,
            turns_dir=self.turns_debug_dir,
            turn_index=self._turn_counter,
            scanner=self.scanner,
            layout=self.config.poker,
            decision_info=decision_info,
            action_label=action_label,
            decision_banner=banner,
        )
        self.last_turn_debug_dir = bundle_dir
        self.logger.info(f"[DEBUG_TURN] Saved turn bundle -> {bundle_dir}")

    def step_frame(
        self,
        window: Any,
        frame: np.ndarray,
    ) -> Optional[tuple[RichTableState, StrategyDecisionV2, ExecutionReport]]:
        """Process a single captured window frame. Returns `(state, decision, exec_report)` if acted, else `None`."""
        try:
            fold_match = self.scanner.scan(frame, "fold", log_scan=False)
            if not fold_match.found:
                return None

            self._turn_counter += 1
            self.logger.debug(
                f"[TURN_DETECTED] fold button visible at {fold_match.center} (score={fold_match.score:.3f})"
            )

            state = self.telemetry.extract_full_state(
                frame,
                mode=self.mode,
                known_bb=self.tracker.table_bb or self.tracker.hand_big_blind,
                fixed_bb=self.fixed_bb,
                record_on_failure=True,
            )
            if not state.is_ready_for_decision:
                self.logger.warning(
                    "[SKIP_TURN] Table state failed validation (waiting for next clean frame)",
                    errors=state.validation_errors,
                )
                self._maybe_save_turn_debug(
                    frame,
                    state,
                    status="skipped_invalid",
                    action_label="skip",
                )
                return None

            self.tracker.update_on_turn(state)
            buyin_ref = self.stocker.baseline_buyin or self.stocker.fixed_buyin or (
                (self.tracker.table_bb * 10) if self.tracker.table_bb else None
            )
            hit_sl, sl_reason = self.tracker.should_stop_loss(
                stop_loss_bi=self.stop_loss_bi,
                buyin=buyin_ref,
            )
            if hit_sl:
                self.stop_loss_triggered = True
                self.stop_loss_reason = sl_reason
                self.logger.warning(f"[STOP_LOSS] Triggered — pausing/stopping session ({sl_reason})")
                self.logger.write_jsonl(
                    "stop_loss",
                    {
                        "hand_id": self.tracker.hand_id,
                        "cumulative_pnl": self.tracker.cumulative_pnl,
                        "completed_hands": self.tracker.completed_hands,
                        "session_bb_per_100": (
                            round(self.tracker.session_bb_per_100, 2)
                            if self.tracker.session_bb_per_100 is not None
                            else None
                        ),
                        "stop_loss_bi": self.stop_loss_bi,
                        "buyin_ref": buyin_ref,
                        "reason": sl_reason,
                    },
                )
                self._maybe_save_turn_debug(
                    frame,
                    state,
                    status="stop_loss",
                    action_label="stop_loss",
                )
                return None

            decision = self.strategy.decide(
                state,
                hero_has_initiative=self.tracker.hero_has_initiative,
            )

            should_stock, stock_reason = self.stocker.observe_and_check_trigger(state, decision)
            if should_stock and self.stocker.immediate_on_target:
                self.logger.info(f"[STOCKER] Triggering immediate table switch ({stock_reason})")
                wealth = state.my_money or self.stocker.hero_table_wealth(state) or 0
                stock_rep = self.stocker.execute_table_switch(
                    window,
                    current_wealth=wealth,
                    initial_frame=frame,
                )
                self._clear_failsafe_pause_if_needed()
                self.last_stock_report = stock_rep
                self._maybe_save_turn_debug(
                    frame,
                    state,
                    status="stock_switch",
                    action_label="stock_switch",
                    decision=decision,
                    stock_report=stock_rep,
                )
                if stock_rep.succeeded and not self.dry_run:
                    self.tracker.reset_table_context()
                    return None

            # Always execute the table action FIRST so when folding, we are confirmed out of the hand
            # before clicking settings -> leave -> switch_table -> play.
            self.tracker.record_hero_action(state, decision.game_action)
            exec_report = self.executor.execute(
                window,
                decision.game_action,
                initial_frame=frame,
            )
            self._clear_failsafe_pause_if_needed()

            if should_stock and (
                self.dry_run or (exec_report.succeeded and exec_report.verified_turn_complete)
            ):
                self.logger.info(f"[STOCKER] Fold verified — switching table now ({stock_reason})")
                post_fold_frame = frame if self.dry_run else self.grab_fn(window)
                stock_rep = self.stocker.execute_table_switch(
                    window,
                    current_wealth=state.my_money or 0,
                    initial_frame=post_fold_frame,
                )
                self.last_stock_report = stock_rep
                self._maybe_save_turn_debug(
                    frame,
                    state,
                    status="stock_switch",
                    action_label="fold_and_stock",
                    decision=decision,
                    exec_report=exec_report,
                    stock_report=stock_rep,
                )
                if stock_rep.succeeded and not self.dry_run:
                    self.tracker.reset_table_context()
                return state, decision, exec_report

            self._maybe_save_turn_debug(
                frame,
                state,
                status="acted",
                action_label=decision.game_action.action.value,
                decision=decision,
                exec_report=exec_report,
            )
            return state, decision, exec_report

        except pydirectinput.FailSafeException:
            if not self._failsafe_paused:
                self._failsafe_paused = True
                self.logger.warning(
                    "[FAILSAFE] Mouse cursor is at (0, 0) — clicks paused until mouse moves away (press Ctrl+C to stop)."
                )
            return None
        except Exception as exc:
            self.logger.error(f"[EXCEPTION] Unhandled error in turn step: {exc!r}")
            self.failure_capture.capture(
                stage="unhandled_turn_exception",
                error=exc,
                game_window_image=frame,
            )
            return None

    def _clear_failsafe_pause_if_needed(self) -> None:
        if self._failsafe_paused:
            self._failsafe_paused = False
            self.logger.info("[FAILSAFE] Mouse moved away from (0, 0) — resuming clicks.")

    def close(self) -> None:
        self.logger.close()


def run_v2(
    config: Optional[AppConfig] = None,
    *,
    mode: GameMode | str = GameMode.CASH_5MAX,
    debug: bool = False,
    debug_turns: bool = False,
    dry_run: bool = False,
    save_examples: bool = False,
    stock_enabled: bool = False,
    stock_multiplier: float = DEFAULT_STOCK_MULTIPLIER,
    stock_buyin: Optional[int] = None,
    stock_immediate: bool = False,
    stop_loss_bi: float = 15.0,
    fixed_bb: Optional[int] = None,
) -> None:
    """Attach to the live GOP3 window and run the Poker v2 bot loop."""
    cfg = config or AppConfig()
    game_window = find_game_window(title=cfg.window_title, size=cfg.window_size)
    session = PokerBotSessionV2(
        config=cfg,
        mode=mode,
        debug=debug,
        debug_turns=debug_turns,
        dry_run=dry_run,
        save_examples=save_examples,
        stock_enabled=stock_enabled,
        stock_multiplier=stock_multiplier,
        stock_buyin=stock_buyin,
        stock_immediate=stock_immediate,
        stop_loss_bi=stop_loss_bi,
        fixed_bb=fixed_bb,
    )
    manual_recorder = ErrorRecorder(ERRORS_DIR)
    recent_snapshots: Deque[Dict[str, Any]] = deque(maxlen=MAX_SNAPSHOTS)

    stock_desc = (
        f"ON ({stock_multiplier:.2f}x"
        + (f", fixed_buyin={stock_buyin:,}" if stock_buyin else ", auto Hand#1 buyin")
        + ")"
        if stock_enabled
        else "OFF"
    )
    sl_desc = f"{stop_loss_bi:g} BI" if stop_loss_bi > 0 else "OFF"
    session.logger.info(
        f"Poker v2 started | mode={session.profile.display_name} dry_run={dry_run} "
        f"bb={fixed_bb or 'auto'} stock={stock_desc} stop_loss={sl_desc} debug={debug} debug_turns={debug_turns} "
        f"log={session.logger.log_file_path}"
    )
    if debug_turns:
        session.logger.info(f"[DEBUG_TURNS] Saving per-turn bundles to {session.turns_debug_dir}")
    if not session.profile.fully_tuned:
        session.logger.warning(
            f"Mode {session.mode.value!r} is using baseline profile parameters (Cash 5-Max is primary tuned target)."
        )
    print("Press F9 anytime to save a test-ready fixture bundle (fixture.png + annotated_preview.png + fixture.json).")

    def _handle_save_hotkey() -> None:
        current_frame = grab_window_bgr(game_window)
        fixture_dir = capture_f9_fixture_bundle(
            current_frame,
            telemetry=session.telemetry,
            scanner=session.scanner,
        )
        session.logger.info(
            f"[F9_FIXTURE] Saved annotated fixture bundle -> {fixture_dir} "
            f'(promote with: python -m gop3.games.poker.v2.fixture_tools promote "{fixture_dir}" --name <tag>)'
        )
        if recent_snapshots:
            _save_manual_snapshot(manual_recorder, recent_snapshots, fallback_window=game_window)

    hotkey_event = threading.Event()
    stop_hotkey = _start_hotkey_listener(hotkey_event.set)

    try:
        while True:
            if hotkey_event.is_set():
                hotkey_event.clear()
                _handle_save_hotkey()

            frame = grab_window_bgr(game_window)
            outcome = session.step_frame(game_window, frame)
            if session.stop_loss_triggered:
                session.logger.warning(f"[STOP_LOSS] Stopping session gracefully: {session.stop_loss_reason}")
                break
            if outcome is None:
                _sleep_with_hotkey(LOOP_SLEEP_SECONDS, _handle_save_hotkey)
                continue

            state, decision, _report = outcome
            act_str = decision.game_action.action.value
            recent_snapshots.append(
                {
                    "game_image": frame,
                    "hand": list(state.hand),
                    "board": list(state.board),
                    "opponents": state.opponents,
                    "my_money": state.my_money,
                    "pot": state.pot,
                    "call_amount": state.call_amount,
                    "decision": act_str,
                    "captured_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            if save_examples:
                _save_example_frame(
                    frame,
                    state.hand,
                    state.board,
                    state.opponents,
                    state.my_money,
                    state.pot,
                    state.call_amount,
                    act_str,
                )

            if not dry_run:
                try:
                    move_to_window_corner(game_window)
                except pydirectinput.FailSafeException:
                    if not session._failsafe_paused:
                        session._failsafe_paused = True
                        session.logger.warning(
                            "[FAILSAFE] Mouse cursor is at (0, 0) — clicks paused until mouse moves away (press Ctrl+C to stop)."
                        )
            else:
                time.sleep(1.2)
            _sleep_with_hotkey(LOOP_SLEEP_SECONDS, _handle_save_hotkey)
    finally:
        stop_hotkey.set()
        session.close()
