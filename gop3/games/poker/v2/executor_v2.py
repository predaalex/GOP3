"""True-center button template scanner and verified multi-step GOP3 click executor."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from gop3.config import RESOURCES_DIR, Point, Rect
from gop3.core.capture import grab_window_bgr, to_grayscale
from gop3.core.input import left_click
from gop3.core.vision import match_template_location, match_template_score
from gop3.games.poker.action_executor import GameAction, PokerAction
from gop3.games.poker.v2.logging_utils import (
    COLOR_FAIL,
    COLOR_INFO,
    COLOR_OK,
    COLOR_WARN,
    FailureCapture,
    PokerV2Logger,
    ROIAnnotation,
)

BUTTON_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "fold": ("poker_fold_button.png",),
    "check": ("poker_check_button.png",),
    "call": ("poker_call_button.png",),
    "call_all_in": ("poker_call_all_in_button.png",),
    "all_in": ("poker_all_in_button.png",),
    "bet": ("poker_bet_button.png",),
    "raise": ("poker_raise_button.png", "poker_raise_button_v2.png"),
    "confirm": ("poker_confirm_button.png",),
    "raise_12": ("poker_raise_12.png",),
    "raise_34": ("poker_raise_34.png",),
    "raise_pot": ("poker_raise_pot_button.png",),
    "raise_all_in": ("poker_raise_all_in_button.png",),
    # Table-switching / profit-stocking flow buttons:
    "settings": ("settings_button.png",),
    "leave": ("leave_button.png",),
    "switch_table": ("switch_table_button.png",),
    "play": ("play_button.png",),
}

# Custom (dx, dy) click offset from matched template top-left + custom safe jitter (jx, jy)
# when a template encompasses multiple icons (e.g. settings_button.png has three-dots at x=34 and exit-door at x=108).
BUTTON_CUSTOM_TARGETS: Dict[str, Tuple[Tuple[int, int], Tuple[int, int]]] = {
    "settings": ((34, 30), (3, 6)),
}

PRESET_TO_BUTTON: Dict[str, str] = {
    "half_pot": "raise_12",
    "three_quarter_pot": "raise_34",
    "pot": "raise_pot",
    "all_in": "raise_all_in",
}


@dataclass(frozen=True)
class ButtonMatch:
    """Detailed template-match result including true center and bounding box."""

    button_name: str
    template_name: str
    found: bool
    score: float
    threshold: float
    matched_box: Optional[Rect] = None
    center: Optional[Point] = None
    jitter_xy: Tuple[int, int] = (6, 4)


@dataclass
class ExecutionReport:
    """Outcome of executing a `GameAction` on the GOP3 window."""

    action: PokerAction
    preset: Optional[str]
    succeeded: bool
    verified_turn_complete: bool
    dry_run: bool = False
    clicks: List[Tuple[str, Point]] = field(default_factory=list)
    scanned: List[ButtonMatch] = field(default_factory=list)
    error_bundle: Optional[Path] = None
    notes: str = ""


class ButtonScanner:
    """Template scanner computing true button centers and logging every candidate score."""

    def __init__(
        self,
        resources_dir: Path = RESOURCES_DIR,
        default_threshold: float = 0.70,
        logger: Optional[PokerV2Logger] = None,
    ) -> None:
        self.resources_dir = Path(resources_dir)
        self.default_threshold = default_threshold
        self.logger = logger
        self._cache: Dict[str, Optional[np.ndarray]] = {}

    def _load_template(self, filename: str) -> Optional[np.ndarray]:
        if filename not in self._cache:
            path = self.resources_dir / filename
            self._cache[filename] = cv.imread(str(path), cv.IMREAD_GRAYSCALE) if path.is_file() else None
        return self._cache[filename]

    def scan(
        self,
        game_window_image: np.ndarray,
        button_name: str,
        threshold: Optional[float] = None,
        log_scan: bool = True,
    ) -> ButtonMatch:
        """Locate `button_name` on `game_window_image` and return true center + peak match score."""
        thresh = self.default_threshold if threshold is None else threshold
        templates = BUTTON_TEMPLATES.get(button_name, ())
        gray = to_grayscale(game_window_image)

        best_score = -1.0
        best_tpl = templates[0] if templates else "<missing>"
        best_box: Optional[Rect] = None
        best_center: Optional[Point] = None
        best_jitter: Tuple[int, int] = (6, 4)

        for tpl_name in templates:
            tpl = self._load_template(tpl_name)
            if tpl is None:
                continue
            score = match_template_score(gray, tpl)
            if score > best_score:
                best_score = score
                best_tpl = tpl_name
                top_left = match_template_location(gray, tpl)
                th, tw = tpl.shape[:2]
                best_box = ((top_left[0], top_left[1]), (top_left[0] + tw, top_left[1] + th))
                if button_name in BUTTON_CUSTOM_TARGETS:
                    (dx, dy), custom_jitter = BUTTON_CUSTOM_TARGETS[button_name]
                    best_center = (top_left[0] + dx, top_left[1] + dy)
                    best_jitter = custom_jitter
                else:
                    best_center = (top_left[0] + tw // 2, top_left[1] + th // 2)
                    best_jitter = (max(2, min(14, tw // 6)), max(2, min(8, th // 6)))

        found = best_score >= thresh and best_center is not None
        match = ButtonMatch(
            button_name=button_name,
            template_name=best_tpl,
            found=found,
            score=max(0.0, float(best_score)),
            threshold=thresh,
            matched_box=best_box,
            center=best_center if found else None,
            jitter_xy=best_jitter,
        )
        if log_scan and self.logger is not None:
            self.logger.log_button_scan(
                button_name=button_name,
                template_name=best_tpl,
                score=match.score,
                threshold=thresh,
                matched_box=best_box,
                click_point=match.center,
            )
        return match


class PokerActionExecutorV2:
    """Executes `GameAction` decisions with multi-button fallbacks, post-click verification, and FailureCapture."""

    def __init__(
        self,
        scanner: Optional[ButtonScanner] = None,
        logger: Optional[PokerV2Logger] = None,
        failure_capture: Optional[FailureCapture] = None,
        grab_fn: Callable[[object], np.ndarray] = grab_window_bgr,
        click_fn: Optional[Callable[[object, Point], None]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        step_delay: float = 0.70,
        jitter: bool = True,
        dry_run: bool = False,
    ) -> None:
        self.logger = logger
        self.scanner = scanner or ButtonScanner(logger=logger)
        self.failure_capture = failure_capture
        self.grab_fn = grab_fn
        self.click_fn = click_fn
        self.sleep_fn = sleep_fn
        self.step_delay = step_delay
        self.jitter = jitter
        self.dry_run = dry_run

    def _perform_click(self, window, match: ButtonMatch) -> Point:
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

        if self.dry_run:
            if self.logger is not None:
                self.logger.log_click_action(
                    button_name=match.button_name,
                    window_xy=win_xy,
                    screen_xy=screen_xy,
                    verified=None,
                    details=f"DRY-RUN score={match.score:.3f}",
                )
            return win_xy

        if self.click_fn is not None:
            self.click_fn(window, win_xy)
        else:
            left_click(window, win_xy, jitter=False)

        if self.logger is not None:
            self.logger.log_click_action(
                button_name=match.button_name,
                window_xy=win_xy,
                screen_xy=screen_xy,
                verified=None,
                details=f"tpl={match.template_name} score={match.score:.3f}",
            )
        self.sleep_fn(self.step_delay)
        return win_xy

    def execute(
        self,
        window,
        game_action: GameAction,
        initial_frame: Optional[np.ndarray] = None,
    ) -> ExecutionReport:
        """Execute `game_action`, verify turn exit, and capture an annotated failure bundle if anything fails."""
        frame = initial_frame if initial_frame is not None else self.grab_fn(window)
        start_frame = frame
        scanned: List[ButtonMatch] = []
        clicks: List[Tuple[str, Point]] = []

        def _try_click_first(candidates: Sequence[str]) -> Optional[ButtonMatch]:
            nonlocal frame
            for btn in candidates:
                m = self.scanner.scan(frame, btn)
                scanned.append(m)
                if m.found:
                    pt = self._perform_click(window, m)
                    clicks.append((btn, pt))
                    if not self.dry_run:
                        frame = self.grab_fn(window)
                    return m
            return None

        action = game_action.action
        preset = game_action.raise_preset
        clicked_ok = False
        notes = ""

        if action == PokerAction.FOLD:
            clicked_ok = _try_click_first(("fold",)) is not None

        elif action == PokerAction.CHECK:
            clicked_ok = _try_click_first(("check",)) is not None

        elif action == PokerAction.CALL:
            # Handle normal CALL button as well as CALL ALL-IN / ALL-IN when facing a shove >= hero stack
            clicked_ok = _try_click_first(("call", "call_all_in", "all_in")) is not None

        elif action == PokerAction.ALL_IN:
            # 1) Direct one-click all-in / call-all-in button on main bar
            if _try_click_first(("all_in", "call_all_in")) is not None:
                clicked_ok = True
            else:
                # 2) Open raise/bet drawer, then click raise_all_in, then optional confirm
                drawer = _try_click_first(("raise", "bet"))
                if drawer is not None:
                    if self.dry_run:
                        clicked_ok = True
                        notes = "dry-run opened drawer for all_in"
                    else:
                        shove_btn = _try_click_first(("raise_all_in", "all_in"))
                        if shove_btn is not None:
                            clicked_ok = True
                            # Click confirm/submit if GOP3 keeps turn active waiting for confirmation
                            fold_still = self.scanner.scan(frame, "fold", log_scan=False)
                            if fold_still.found:
                                _try_click_first(("confirm", "raise", "bet"))

        elif action == PokerAction.RAISE:
            drawer = _try_click_first(("bet", "raise"))
            if drawer is not None:
                if self.dry_run:
                    clicked_ok = True
                    notes = f"dry-run opened drawer for preset={preset}"
                else:
                    preset_btn_name = PRESET_TO_BUTTON.get(preset or "", "")
                    if preset_btn_name:
                        picked = _try_click_first((preset_btn_name,))
                        clicked_ok = picked is not None
                    else:
                        # Min-raise: slider defaults to minimum raise; submit via confirm/raise/bet
                        clicked_ok = True

                    # If turn is still open after selecting preset, click confirm / submit button
                    if clicked_ok:
                        fold_still = self.scanner.scan(frame, "fold", log_scan=False)
                        if fold_still.found:
                            _try_click_first(("confirm", "bet", "raise"))

        # Post-click verification: once we act, the FOLD button should disappear
        if self.dry_run:
            verified = clicked_ok
        elif clicked_ok:
            post_fold = self.scanner.scan(frame, "fold", log_scan=True)
            scanned.append(post_fold)
            verified = not post_fold.found
            if not verified:
                notes = f"Fold button still visible post-click (score={post_fold.score:.3f})"
        else:
            verified = False
            notes = f"No clickable template matched for action={action.value} preset={preset}"

        bundle_path: Optional[Path] = None
        if (not clicked_ok or not verified) and self.failure_capture is not None:
            anns: List[ROIAnnotation] = []
            for m in scanned:
                if m.matched_box is not None:
                    anns.append(
                        ROIAnnotation(
                            label=f"btn:{m.button_name}",
                            coords=m.matched_box,
                            text=f"{m.score:.2f}",
                            color=COLOR_OK if m.found else COLOR_WARN,
                        )
                    )
            pts = [(name, pt, COLOR_INFO if clicked_ok else COLOR_FAIL) for name, pt in clicks]
            bundle_path = self.failure_capture.capture(
                stage=f"exec_{action.value}",
                error=notes or f"Execution failed for {action.value}",
                game_window_image=start_frame,
                annotations=anns,
                points=pts,
                extra_images={"post_click_window": frame} if frame is not start_frame else None,
                extra={
                    "action": action.value,
                    "preset": preset,
                    "clicked_ok": clicked_ok,
                    "verified": verified,
                    "clicks": clicks,
                    "scanned": [
                        {
                            "button": m.button_name,
                            "template": m.template_name,
                            "found": m.found,
                            "score": round(m.score, 4),
                            "center": m.center,
                        }
                        for m in scanned
                    ],
                },
            )

        return ExecutionReport(
            action=action,
            preset=preset,
            succeeded=clicked_ok,
            verified_turn_complete=verified,
            dry_run=self.dry_run,
            clicks=clicks,
            scanned=scanned,
            error_bundle=bundle_path,
            notes=notes,
        )
