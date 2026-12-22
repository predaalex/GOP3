"""Auto-discovering real-screenshot test suite for `tests/fixtures/poker_v2/` + F9 fixture promoter tests.

Drop any `<name>.png` + `<name>.json` pair into `tests/fixtures/poker_v2/` (or run
`python -m gop3.games.poker.v2.fixture_tools promote <f9_folder> --name <name>`) and pytest
automatically validates every non-null field declared in the sidecar JSON!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import cv2 as cv
import pytest

from gop3.config import PROJECT_ROOT
from gop3.games.poker.v2.executor_v2 import ButtonScanner
from gop3.games.poker.v2.fixture_tools import (
    POKER_V2_FIXTURES_DIR,
    capture_f9_fixture_bundle,
    promote_fixture,
    scan_all_known_buttons,
)
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2
from gop3.games.poker.v2.state import Street
from gop3.games.poker.v2.telemetry import PokerTelemetryExtractorV2


def discover_v2_sidecar_fixtures() -> List[Path]:
    if not POKER_V2_FIXTURES_DIR.is_dir():
        return []
    return sorted(
        p
        for p in POKER_V2_FIXTURES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".png" and p.with_suffix(".json").is_file()
    )


@pytest.fixture(scope="module")
def shared_telemetry() -> PokerTelemetryExtractorV2:
    return PokerTelemetryExtractorV2(ocr=PokerOCRV2())


@pytest.mark.parametrize(
    "png_path",
    discover_v2_sidecar_fixtures(),
    ids=lambda p: p.name,
)
def test_real_v2_sidecar_fixture(png_path: Path, shared_telemetry: PokerTelemetryExtractorV2) -> None:
    """Assert every non-null ground-truth field in `<fixture>.json` against live v2 extraction."""
    spec = json.loads(png_path.with_suffix(".json").read_text(encoding="utf-8"))
    img = cv.imread(str(png_path))
    assert img is not None, f"Failed to read {png_path}"

    state = shared_telemetry.extract_full_state(img, record_on_failure=False)
    scanner = ButtonScanner()

    if spec.get("bank_balance") is not None:
        assert state.bank_balance == spec["bank_balance"]
    if spec.get("my_money") is not None:
        assert state.my_money == spec["my_money"]
    if spec.get("pot") is not None:
        assert state.pot == spec["pot"]
    if spec.get("call_amount") is not None:
        assert state.call_amount == spec["call_amount"]
    if spec.get("hand") is not None:
        assert state.hand == spec["hand"]
    if spec.get("board") is not None:
        assert state.board == spec["board"]
    if spec.get("hand_rank_label") is not None:
        assert state.hand_rank_label == spec["hand_rank_label"]
    if spec.get("dealer_seat") is not None:
        assert state.dealer_seat == spec["dealer_seat"]
    if spec.get("hero_position") is not None:
        assert state.hero_position.value == spec["hero_position"]
    if spec.get("opponents") is not None:
        assert state.opponents == spec["opponents"]
    if spec.get("inferred_bb") is not None and state.street == Street.PREFLOP:
        assert state.inferred_bb == spec["inferred_bb"]
    if spec.get("occupied_seats") is not None:
        assert [s.seat_id for s in state.seats if s.is_occupied] == sorted(spec["occupied_seats"])
    if spec.get("active_seats") is not None:
        assert [s.seat_id for s in state.seats if s.is_active_in_hand] == sorted(spec["active_seats"])
    if spec.get("seat_actions") is not None:
        for sid_str, exp_act in spec["seat_actions"].items():
            assert state.seats[int(sid_str)].last_action.value == exp_act
    if spec.get("seat_stacks") is not None:
        for sid_str, exp_stack in spec["seat_stacks"].items():
            assert state.seats[int(sid_str)].stack == exp_stack
    if spec.get("seat_bets") is not None:
        for sid_str, exp_bet in spec["seat_bets"].items():
            assert state.seats[int(sid_str)].street_bet == exp_bet
    if spec.get("visible_buttons") is not None:
        found = {bm.button_name for bm in scan_all_known_buttons(scanner, img) if bm.found}
        for req_btn in spec["visible_buttons"]:
            assert req_btn in found, f"{png_path.name}: expected button {req_btn!r} in {sorted(found)}"


def test_f9_capture_bundle_and_promote_fixture_workflow(
    shared_telemetry: PokerTelemetryExtractorV2,
    tmp_path: Path,
) -> None:
    """Verify F9 capture creates fixture.png + annotated_preview.png + fixture.json and promotes cleanly."""
    src_img = cv.imread(str(PROJECT_ROOT / "tests" / "fixtures" / "poker_table" / "3051478_400000_0.png"))
    assert src_img is not None

    bundle = capture_f9_fixture_bundle(
        src_img,
        telemetry=shared_telemetry,
        base_dir=tmp_path / "f9_captures",
        tag="turn_empty_seat1",
    )
    assert (bundle / "fixture.png").is_file()
    assert (bundle / "annotated_preview.png").is_file()
    assert (bundle / "fixture.json").is_file()

    sidecar = json.loads((bundle / "fixture.json").read_text(encoding="utf-8"))
    assert sidecar["hand"] == ["As", "Th"]
    assert sidecar["board"] == ["8c", "6h", "3s", "3d", ""]
    assert sidecar["occupied_seats"] == [0, 2, 3]
    assert sidecar["active_seats"] == [2, 3]
    assert "settings" in sidecar["visible_buttons"]

    out_png, out_json = promote_fixture(bundle, name="empty_seat1_turn", dest_dir=tmp_path / "promoted")
    assert out_png.is_file() and out_json.is_file()
