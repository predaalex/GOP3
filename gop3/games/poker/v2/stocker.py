"""Profit-locking ('Stocking') manager: stashes winnings via GOP3's 4-click table-switch flow.

Why 2.5x is the default optimal value-return multiplier (configurable via `--stock-mult`, e.g. 2.0 or 3.0):
  - With auto top-up enabled at initial buy-in B0 (e.g. 40,000), sitting above 3x-5x B0 exposes all accumulated
    winnings to a single deep-stack cooler (set-over-set, KK vs AA) while table variance scales with stack^2.
  - Leaving too early (<1.8x) forfeits deep-stack coverage against 1x-2x recreational opponents and pays
    ~8 seconds of lobby transition downtime too frequently.
  - At **2.5x B0** (e.g. 40k -> 100k, locking +60k profit; or **2.0x** for strict double-up locking 40k -> 80k),
    Hero covers standard 1x-2x fish stacks for maximum value extraction, then ratchets profit permanently off
    the table on the very next 0-EV preflop FOLD (never folding AA/KK or abandoning an invested postflop pot!).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from gop3.config import Point
from gop3.core.capture import grab_window_bgr
from gop3.core.input import left_click
from gop3.games.poker.action_executor import PokerAction
from gop3.games.poker.v2.executor_v2 import ButtonMatch, ButtonScanner
from gop3.games.poker.v2.logging_utils import (
    COLOR_FAIL,
    COLOR_INFO,
    COLOR_OK,
    COLOR_WARN,
    FailureCapture,
    PokerV2Logger,
    ROIAnnotation,
)
from gop3.games.poker.v2.ranges import starting_hand_top_pct
from gop3.games.poker.v2.state import RichTableState, Street
from gop3.games.poker.v2.strategy_v2 import StrategyDecisionV2

DEFAULT_STOCK_MULTIPLIER: float = 2.5


@dataclass
class StockSwitchReport:
    """Detailed execution result of the 4-click table-switch sequence."""

    triggered: bool
    succeeded: bool
    dry_run: bool = False
    baseline_buyin: int = 0
    stack_at_switch: int = 0
    stashed_profit: int = 0
    clicks: List[Tuple[str, Point]] = field(default_factory=list)
    failed_step: Optional[str] = None
    error_bundle: Optional[Path] = None
    notes: str = ""


class TableStocker:
    """Monitors Hero's table stack against Hand #1 buy-in and executes `settings -> leave -> switch_table -> play`."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        multiplier: float = DEFAULT_STOCK_MULTIPLIER,
        fixed_buyin: Optional[int] = None,
        immediate_on_target: bool = False,
        scanner: Optional[ButtonScanner] = None,
        logger: Optional[PokerV2Logger] = None,
        failure_capture: Optional[FailureCapture] = None,
        grab_fn: Callable[[object], np.ndarray] = grab_window_bgr,
        click_fn: Optional[Callable[[object, Point], None]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        poll_interval: float = 0.35,
        step_timeout: float = 8.0,
        post_play_delay: float = 2.0,
        button_threshold: float = 0.68,
        jitter: bool = True,
        dry_run: bool = False,
    ) -> None:
        if multiplier <= 1.05:
            raise ValueError(f"stock multiplier must be > 1.05 (e.g. 2.0, 2.5, 3.0), got {multiplier}")
        self.enabled = enabled
        self.multiplier = float(multiplier)
        self.fixed_buyin = fixed_buyin
        self.immediate_on_target = immediate_on_target
        self.logger = logger
        self.scanner = scanner or ButtonScanner(logger=logger)
        self.failure_capture = failure_capture
        self.grab_fn = grab_fn
        self.click_fn = click_fn
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self.poll_interval = poll_interval
        self.step_timeout = step_timeout
        self.post_play_delay = post_play_delay
        self.button_threshold = button_threshold
        self.jitter = jitter
        self.dry_run = dry_run

        self.baseline_buyin: Optional[int] = fixed_buyin
        self.tables_switched: int = 0
        self.total_stashed_profit: int = 0
        self._armed_logged: bool = False

    @property
    def target_stack(self) -> Optional[int]:
        if self.baseline_buyin is None:
            return None
        return int(round(self.baseline_buyin * self.multiplier))

    def hero_table_wealth(self, state: RichTableState) -> Optional[int]:
        """Total chips belonging to Hero at the start of the current decision (`my_money + hero_street_bet`)."""
        if state.my_money is None:
            return None
        return int(state.my_money + (state.hero_street_bet or 0))

    def observe_and_check_trigger(
        self,
        state: RichTableState,
        decision: StrategyDecisionV2,
    ) -> Tuple[bool, str]:
        """Initialize baseline on Hand #1 if needed, and return `(should_switch_now, reason)`."""
        if not self.enabled:
            return False, "disabled"

        wealth = self.hero_table_wealth(state)
        if wealth is None or wealth <= 0:
            return False, "unknown_stack"

        if self.baseline_buyin is None:
            self.baseline_buyin = self.fixed_buyin if self.fixed_buyin is not None else wealth
            self._armed_logged = False
            if self.logger is not None:
                self.logger.info(
                    f"[STOCKER] Baseline buy-in locked at {self.baseline_buyin:,} chips | "
                    f"stock target = {self.target_stack:,} ({self.multiplier:.2f}x)"
                )
            return False, "baseline_initialized"

        target = self.target_stack
        assert target is not None
        # Walk-away stack is strictly `my_money` (chips Hero keeps off the table after folding).
        walkaway_stack = state.my_money
        if walkaway_stack is None or walkaway_stack <= 0:
            return False, "unknown_walkaway_stack"

        if walkaway_stack < target:
            self._armed_logged = False
            if self.logger is not None:
                self.logger.debug(
                    f"[STOCKER] stack={walkaway_stack:,} < target={target:,}"
                )
            return False, f"below_target ({walkaway_stack:,} < {target:,})"

        if not self._armed_logged:
            self._armed_logged = True
            if self.logger is not None:
                self.logger.info(
                    f"[STOCKER] Target reached ({walkaway_stack:,} >= {target:,})! "
                    "Armed to switch right after next FOLD."
                )

        if self.immediate_on_target:
            return True, f"immediate_target_reached ({walkaway_stack:,} >= {target:,})"

        # Switch ONLY when Strategy v2 selects FOLD (preflop, flop, turn, or river).
        # The runner clicks and verifies FOLD first so we are out of the hand with 0 extra chips lost.
        act = decision.game_action.action
        if act == PokerAction.FOLD:
            return True, f"post_fold_exit ({walkaway_stack:,} >= {target:,}, street={state.street.value})"

        if self.logger is not None:
            self.logger.debug(
                f"[STOCKER] Armed ({walkaway_stack:,} >= {target:,}) — finishing live hand ({act.value})"
            )
        return False, f"playing_live_hand_first ({act.value})"

    def reset_for_new_table(self) -> None:
        """Clear per-table baseline so Hand #1 on the new table locks its fresh starting stack."""
        self.baseline_buyin = self.fixed_buyin
        self._armed_logged = False

    def _click_match(self, window, match: ButtonMatch) -> Point:
        assert match.center is not None
        cx, cy = match.center
        if self.jitter and not self.dry_run:
            jx, jy = match.jitter_xy
            cx += random.randint(-jx, jx)
            cy += random.randint(-jy, jy)
        win_xy = (cx, cy)
        win_left = int(getattr(window, "left", 0))
        win_top = int(getattr(window, "top", 0))
        screen_xy = (win_left + cx, win_top + cy)

        if not self.dry_run:
            if self.click_fn is not None:
                self.click_fn(window, win_xy)
            else:
                left_click(window, win_xy, jitter=False)

        if self.logger is not None:
            self.logger.log_click_action(
                button_name=f"stock:{match.button_name}",
                window_xy=win_xy,
                screen_xy=screen_xy,
                verified=None,
                details=f"{'DRY-RUN ' if self.dry_run else ''}tpl={match.template_name} score={match.score:.3f}",
            )
        return win_xy

    def _wait_for_button(
        self,
        window,
        button_name: str,
        *,
        initial_frame: Optional[np.ndarray] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[Optional[ButtonMatch], np.ndarray, ButtonMatch]:
        """Poll window frames until `button_name` matches above threshold or `timeout` elapses."""
        max_wait = self.step_timeout if timeout is None else timeout
        deadline = self.clock_fn() + max_wait
        frame = initial_frame if initial_frame is not None else self.grab_fn(window)
        best_seen = self.scanner.scan(frame, button_name, threshold=self.button_threshold, log_scan=True)
        if best_seen.found:
            return best_seen, frame, best_seen

        while self.clock_fn() < deadline:
            self.sleep_fn(self.poll_interval)
            frame = self.grab_fn(window)
            m = self.scanner.scan(frame, button_name, threshold=self.button_threshold, log_scan=False)
            if m.score > best_seen.score:
                best_seen = m
            if m.found:
                if self.logger is not None:
                    self.logger.log_button_scan(
                        button_name=button_name,
                        template_name=m.template_name,
                        score=m.score,
                        threshold=m.threshold,
                        matched_box=m.matched_box,
                        click_point=m.center,
                    )
                return m, frame, m

        return None, frame, best_seen

    def execute_table_switch(
        self,
        window,
        *,
        current_wealth: int,
        initial_frame: Optional[np.ndarray] = None,
    ) -> StockSwitchReport:
        """Execute `settings (three dots) -> leave -> switch_table -> play` with polling and FailureCapture."""
        base = self.baseline_buyin or current_wealth
        expected_stash = max(0, current_wealth - base)
        frame = initial_frame if initial_frame is not None else self.grab_fn(window)
        clicks: List[Tuple[str, Point]] = []
        scanned_history: List[ButtonMatch] = []

        if self.logger is not None:
            self.logger.info(
                f"[STOCKER] Starting 4-click table switch | stack={current_wealth:,} "
                f"baseline={base:,} expected_stash=+{expected_stash:,} dry_run={self.dry_run}"
            )

        # In dry-run mode, verify settings_button (or already-open leave_button) is detectable without clicking
        if self.dry_run:
            m_leave = self.scanner.scan(frame, "leave", threshold=self.button_threshold)
            m_set = self.scanner.scan(frame, "settings", threshold=self.button_threshold)
            ok = m_leave.found or m_set.found
            if m_set.found:
                pt = self._click_match(window, m_set)
                clicks.append(("settings", pt))
            return StockSwitchReport(
                triggered=True,
                succeeded=ok,
                dry_run=True,
                baseline_buyin=base,
                stack_at_switch=current_wealth,
                stashed_profit=expected_stash if ok else 0,
                clicks=clicks,
                failed_step=None if ok else "settings",
                notes="dry-run verified settings three-dots button",
            )

        # Step 1: Open three-dots menu (`settings_button.png`) unless `leave_button.png` is already open
        leave_already = self.scanner.scan(frame, "leave", threshold=self.button_threshold, log_scan=False)
        if not leave_already.found:
            m_settings, frame, peak_set = self._wait_for_button(
                window,
                "settings",
                initial_frame=frame,
                timeout=min(3.0, self.step_timeout),
            )
            scanned_history.append(peak_set)
            if m_settings is None:
                return self._record_switch_failure(
                    failed_step="settings",
                    frame=frame,
                    base=base,
                    current_wealth=current_wealth,
                    clicks=clicks,
                    scanned=scanned_history,
                )
            clicks.append(("settings", self._click_match(window, m_settings)))
            frame = None  # Force fresh grab on next step

        # Steps 2 -> 3 -> 4: `leave` -> `switch_table` -> `play`
        for step_btn in ("leave", "switch_table", "play"):
            matched, last_frame, peak = self._wait_for_button(
                window,
                step_btn,
                initial_frame=frame,
                timeout=self.step_timeout,
            )
            frame = None
            scanned_history.append(peak)
            if matched is None:
                return self._record_switch_failure(
                    failed_step=step_btn,
                    frame=last_frame,
                    base=base,
                    current_wealth=current_wealth,
                    clicks=clicks,
                    scanned=scanned_history,
                )
            clicks.append((step_btn, self._click_match(window, matched)))

        # Success! Wait briefly for new table seat-in animation, update cumulative profit, and reset baseline
        if self.post_play_delay > 0:
            self.sleep_fn(self.post_play_delay)

        self.tables_switched += 1
        self.total_stashed_profit += expected_stash
        self.reset_for_new_table()

        if self.logger is not None:
            self.logger.info(
                f"[STOCKER] Switch #{self.tables_switched} COMPLETE! "
                f"Stashed +{expected_stash:,} chips | Cumulative stashed = +{self.total_stashed_profit:,}"
            )
            self.logger.write_jsonl(
                "table_switch",
                {
                    "switch_number": self.tables_switched,
                    "baseline_buyin": base,
                    "stack_at_switch": current_wealth,
                    "stashed_profit": expected_stash,
                    "total_stashed_profit": self.total_stashed_profit,
                    "clicks": clicks,
                },
            )

        return StockSwitchReport(
            triggered=True,
            succeeded=True,
            dry_run=False,
            baseline_buyin=base,
            stack_at_switch=current_wealth,
            stashed_profit=expected_stash,
            clicks=clicks,
            notes=f"Switched table #{self.tables_switched} and stashed +{expected_stash:,}",
        )

    def _record_switch_failure(
        self,
        *,
        failed_step: str,
        frame: np.ndarray,
        base: int,
        current_wealth: int,
        clicks: List[Tuple[str, Point]],
        scanned: List[ButtonMatch],
    ) -> StockSwitchReport:
        err_msg = f"Stocking table-switch timed out waiting for button={failed_step!r}"
        bundle: Optional[Path] = None
        if self.failure_capture is not None:
            anns = [
                ROIAnnotation(
                    label=f"stock:{m.button_name}",
                    coords=m.matched_box,
                    text=f"{m.score:.2f}",
                    color=COLOR_OK if m.found else COLOR_WARN,
                )
                for m in scanned
                if m.matched_box is not None
            ]
            pts = [(name, pt, COLOR_INFO) for name, pt in clicks]
            bundle = self.failure_capture.capture(
                stage=f"stock_{failed_step}",
                error=err_msg,
                game_window_image=frame,
                annotations=anns,
                points=pts,
                extra={
                    "failed_step": failed_step,
                    "baseline_buyin": base,
                    "current_wealth": current_wealth,
                    "clicks_completed": clicks,
                    "peak_scores": {m.button_name: round(m.score, 4) for m in scanned},
                },
            )
        return StockSwitchReport(
            triggered=True,
            succeeded=False,
            dry_run=False,
            baseline_buyin=base,
            stack_at_switch=current_wealth,
            stashed_profit=0,
            clicks=clicks,
            failed_step=failed_step,
            error_bundle=bundle,
            notes=err_msg,
        )
