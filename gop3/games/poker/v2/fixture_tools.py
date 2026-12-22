"""Live F9 fixture bundle capture, annotated preview generator, and 1-command test-fixture promoter."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from gop3.config import ERRORS_DIR, PROJECT_ROOT, PokerLayout
from gop3.games.poker.v2.card_validator import HAND_RANK_BADGE_ROI
from gop3.games.poker.v2.executor_v2 import BUTTON_TEMPLATES, ButtonMatch, ButtonScanner
from gop3.games.poker.v2.logging_utils import (
    COLOR_FAIL,
    COLOR_INFO,
    COLOR_OK,
    COLOR_WARN,
    ROIAnnotation,
    _json_safe,
    annotate_game_window,
)
from gop3.games.poker.v2.ocr_v2 import MY_MONEY_WIDE_ROI, PokerOCRV2
from gop3.games.poker.v2.state import OpponentAction, RichTableState
from gop3.games.poker.v2.telemetry import HERO_BET_PILL_ROI, SEAT_ROIS, PokerTelemetryExtractorV2

POKER_V2_FIXTURES_DIR: Path = PROJECT_ROOT / "tests" / "fixtures" / "poker_v2"
F9_CAPTURES_DIR: Path = ERRORS_DIR / "poker_v2_captures"


def build_annotated_preview(
    frame: np.ndarray,
    state: RichTableState,
    button_matches: Sequence[ButtonMatch] = (),
    layout: Optional[PokerLayout] = None,
    decision_banner: Optional[str] = None,
) -> np.ndarray:
    """Overlay all v2 ROIs (cards, seats, stacks, bets, actions, dealer, buttons) onto a copy of `frame`."""
    lay = layout or PokerLayout()
    anns: List[ROIAnnotation] = [
        ROIAnnotation(
            "bank_balance",
            lay.bank_balance,
            str(state.bank_balance),
            COLOR_OK if state.bank_balance is not None else COLOR_FAIL,
        ),
        ROIAnnotation(
            "my_money",
            MY_MONEY_WIDE_ROI,
            str(state.my_money),
            COLOR_OK if state.my_money is not None else COLOR_FAIL,
        ),
        ROIAnnotation(
            "pot",
            lay.pot,
            str(state.pot),
            COLOR_OK if state.pot is not None else COLOR_FAIL,
        ),
        ROIAnnotation(
            "call",
            lay.call_button,
            str(state.call_amount),
            COLOR_OK if state.call_amount is not None else COLOR_FAIL,
        ),
        ROIAnnotation("rank", HAND_RANK_BADGE_ROI, state.hand_rank_label or "-", COLOR_INFO),
    ]

    if state.hero_street_bet is not None:
        anns.append(ROIAnnotation("hero_bet", HERO_BET_PILL_ROI, str(state.hero_street_bet), COLOR_INFO))

    card_boxes = [
        ("L", lay.left_card, state.hand[0] if len(state.hand) > 0 else ""),
        ("R", lay.right_card, state.hand[1] if len(state.hand) > 1 else ""),
        ("F1", lay.flop1, state.board[0] if len(state.board) > 0 else ""),
        ("F2", lay.flop2, state.board[1] if len(state.board) > 1 else ""),
        ("F3", lay.flop3, state.board[2] if len(state.board) > 2 else ""),
        ("T", lay.turn, state.board[3] if len(state.board) > 3 else ""),
        ("Rv", lay.river, state.board[4] if len(state.board) > 4 else ""),
    ]
    for lbl, rect, code in card_boxes:
        if code or lbl in ("L", "R"):
            anns.append(ROIAnnotation(lbl, rect, code or "??", COLOR_OK if code else COLOR_FAIL))

    for seat, rois in zip(state.seats, SEAT_ROIS):
        status = "ACT" if seat.is_active_in_hand else ("OCC" if seat.is_occupied else "EMPTY")
        d_tag = " (D)" if seat.is_dealer else ""
        color = COLOR_OK if seat.is_active_in_hand else (COLOR_WARN if seat.is_occupied else COLOR_INFO)
        anns.append(
            ROIAnnotation(
                f"S{seat.seat_id}:{status}{d_tag}",
                rois.stack,
                str(seat.stack),
                color,
            )
        )
        if seat.last_action != OpponentAction.NONE:
            anns.append(
                ROIAnnotation(
                    f"S{seat.seat_id}_act",
                    rois.action_badge,
                    seat.last_action.value,
                    COLOR_WARN,
                    label_position="below",
                )
            )
        if seat.street_bet is not None:
            anns.append(
                ROIAnnotation(f"S{seat.seat_id}_bet", rois.bet_pill, str(seat.street_bet), COLOR_INFO)
            )

    points = []
    for bm in button_matches:
        if bm.found and bm.matched_box is not None and bm.center is not None:
            anns.append(ROIAnnotation(f"btn:{bm.button_name}", bm.matched_box, f"{bm.score:.2f}", COLOR_OK))
            points.append((bm.button_name, bm.center, COLOR_OK))

    canvas = annotate_game_window(frame, annotations=anns, points=points)
    if decision_banner:
        h, w = canvas.shape[:2]
        font = cv.FONT_HERSHEY_SIMPLEX
        font_scale = 0.62
        thickness = 2
        (text_w, text_h), baseline = cv.getTextSize(decision_banner, font, font_scale, thickness)
        x1, y1 = 12, 12
        x2 = min(w - 12, x1 + text_w + 16)
        y2 = min(h - 12, max(46, y1 + text_h + baseline + 14))
        cv.rectangle(canvas, (x1, y1), (x2, y2), (20, 20, 20), -1)
        cv.rectangle(canvas, (x1, y1), (x2, y2), COLOR_WARN, 2)
        cv.putText(canvas, decision_banner, (x1 + 8, y1 + text_h + 7), font, font_scale, COLOR_WARN, thickness, cv.LINE_AA)
    return canvas


def build_sidecar_template(
    state: RichTableState,
    button_matches: Sequence[ButtonMatch] = (),
    notes: str = "",
) -> Dict[str, Any]:
    """Build a human-editable ground-truth JSON sidecar template for `tests/fixtures/poker_v2/`.

    Note: In `test_real_fixtures_suite.py`, any field set to `null` or deleted is skipped, so you only
    need to keep the fields relevant to what that screenshot is testing!
    """
    return {
        "notes": notes
        or "Auto-generated by F9/fixture_tools. Edit any misread field or remove fields you do not want to assert.",
        "bank_balance": state.bank_balance,
        "my_money": state.my_money,
        "pot": state.pot,
        "call_amount": state.call_amount,
        "hand": list(state.hand),
        "board": list(state.board),
        "hand_rank_label": state.hand_rank_label or None,
        "dealer_seat": state.dealer_seat,
        "hero_position": state.hero_position.value if state.dealer_seat is not None else None,
        "opponents": state.opponents,
        "inferred_bb": state.inferred_bb,
        "occupied_seats": [s.seat_id for s in state.seats if s.is_occupied],
        "active_seats": [s.seat_id for s in state.seats if s.is_active_in_hand],
        "seat_actions": {
            str(s.seat_id): s.last_action.value
            for s in state.seats
            if s.last_action != OpponentAction.NONE
        },
        "seat_stacks": {
            str(s.seat_id): s.stack
            for s in state.seats
            if s.is_occupied and s.stack is not None
        },
        "seat_bets": {
            str(s.seat_id): s.street_bet
            for s in state.seats
            if s.street_bet is not None
        },
        "visible_buttons": sorted(bm.button_name for bm in button_matches if bm.found),
    }


def scan_all_known_buttons(scanner: ButtonScanner, frame: np.ndarray) -> List[ButtonMatch]:
    """Scan every registered GOP3 button template (table actions + stocking menu buttons) quietly."""
    return [scanner.scan(frame, name, log_scan=False) for name in BUTTON_TEMPLATES]


def save_turn_debug_bundle(
    frame: np.ndarray,
    *,
    state: RichTableState,
    turns_dir: Path,
    turn_index: int,
    scanner: Optional[ButtonScanner] = None,
    layout: Optional[PokerLayout] = None,
    decision_info: Optional[Dict[str, Any]] = None,
    action_label: str = "turn",
    decision_banner: Optional[str] = None,
) -> Path:
    """Save `fixture.png`, `annotated_preview.png`, and `fixture.json` (with decision) without re-running OCR."""
    sc = scanner or ButtonScanner()
    buttons = scan_all_known_buttons(sc, frame)
    preview = build_annotated_preview(
        frame,
        state,
        buttons,
        layout=layout,
        decision_banner=decision_banner,
    )
    sidecar = build_sidecar_template(state, buttons, notes="Auto-captured by --debug-turns.")
    if decision_info is not None:
        sidecar["decision"] = _json_safe(decision_info)

    now = datetime.now()
    safe_action_label = "".join(c if (c.isalnum() or c in "_-") else "_" for c in action_label).strip("_") or "turn"
    folder_name = (
        f"{turn_index:04d}_{now.strftime('%H%M%S')}_"
        f"{state.street.value.lower()}_{state.hero_position.value.lower()}_{safe_action_label}"
    )
    out_dir = Path(turns_dir) / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cv.imwrite(str(out_dir / "fixture.png"), frame)
    cv.imwrite(str(out_dir / "annotated_preview.png"), preview)
    (out_dir / "fixture.json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_dir


def capture_f9_fixture_bundle(
    frame: np.ndarray,
    *,
    telemetry: PokerTelemetryExtractorV2,
    scanner: Optional[ButtonScanner] = None,
    base_dir: Path = F9_CAPTURES_DIR,
    tag: str = "",
) -> Path:
    """Save `fixture.png`, `annotated_preview.png`, and pre-filled `fixture.json` for fast test creation."""
    sc = scanner or ButtonScanner()
    state = telemetry.extract_full_state(frame, record_on_failure=False)
    buttons = scan_all_known_buttons(sc, frame)
    preview = build_annotated_preview(frame, state, buttons, layout=telemetry.layout)
    sidecar = build_sidecar_template(state, buttons)

    now = datetime.now()
    day_dir = Path(base_dir) / now.strftime("%Y-%m-%d")
    suffix = f"_{tag}" if tag else ""
    folder_name = f"{now.strftime('%H%M%S_%f')}_{state.street.value.lower()}_{state.hero_position.value.lower()}{suffix}"
    out_dir = day_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cv.imwrite(str(out_dir / "fixture.png"), frame)
    cv.imwrite(str(out_dir / "annotated_preview.png"), preview)
    (out_dir / "fixture.json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_dir


def promote_fixture(
    source: Path,
    *,
    name: str,
    dest_dir: Path = POKER_V2_FIXTURES_DIR,
    telemetry: Optional[PokerTelemetryExtractorV2] = None,
    overwrite: bool = False,
) -> Tuple[Path, Path]:
    """Promote an F9 capture folder or raw PNG into `tests/fixtures/poker_v2/<name>.png` + `<name>.json`."""
    src = Path(source)
    if src.is_dir():
        png_src = src / "fixture.png"
        if not png_src.is_file():
            png_src = src / "game_window.png"
        json_src = src / "fixture.json"
    else:
        png_src = src
        json_src = src.with_suffix(".json")

    if not png_src.is_file():
        raise FileNotFoundError(f"Could not locate PNG screenshot inside {src}")

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in name).strip("_")
    if not safe_name:
        raise ValueError("Fixture name must contain alphanumeric characters.")

    target_png = dest / f"{safe_name}.png"
    target_json = dest / f"{safe_name}.json"
    if not overwrite and (target_png.exists() or target_json.exists()):
        raise FileExistsError(f"Fixture {safe_name!r} already exists in {dest} (pass --overwrite to replace).")

    shutil.copy2(png_src, target_png)

    if json_src.is_file():
        shutil.copy2(json_src, target_json)
    else:
        img = cv.imread(str(target_png))
        if img is None:
            raise ValueError(f"Failed to read image {target_png}")
        telem = telemetry or PokerTelemetryExtractorV2(ocr=PokerOCRV2())
        sc = ButtonScanner()
        state = telem.extract_full_state(img, record_on_failure=False)
        buttons = scan_all_known_buttons(sc, img)
        sidecar = build_sidecar_template(state, buttons)
        target_json.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return target_png, target_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GOP3 Poker v2 fixture promoter (turns F9 captures or PNGs into pytest fixtures)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prom = sub.add_parser("promote", help="Promote an F9 capture folder or PNG into tests/fixtures/poker_v2/.")
    p_prom.add_argument("source", type=Path, help="Path to F9 capture folder, error bundle folder, or .png file.")
    p_prom.add_argument("--name", required=True, help="Target fixture basename (e.g. empty_seat0_dealer2_river).")
    p_prom.add_argument("--overwrite", action="store_true", help="Overwrite if fixture name already exists.")

    args = parser.parse_args()
    if args.cmd == "promote":
        png_out, json_out = promote_fixture(args.source, name=args.name, overwrite=args.overwrite)
        print(f"[PROMOTED] {png_out}")
        print(f"[SIDECAR ] {json_out}")
        print("Review/edit the JSON sidecar if needed, then run: pytest tests/poker_v2/test_real_fixtures_suite.py -v")


if __name__ == "__main__":
    main()
