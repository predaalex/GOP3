"""Side-by-side replay of real GOP3 fixture screenshots comparing Poker v1 vs Poker v2 telemetry & decisions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2 as cv

from gop3.config import PROJECT_ROOT
from gop3.core.errors import ErrorRecorder
from gop3.games.poker import simulation as v1_sim
from gop3.games.poker.action_executor import translate_strategy_to_game_action
from gop3.games.poker.extractor import PokerTableExtractor
from gop3.games.poker.strategy import conservative_continue_prob, decide_action_pro
from gop3.games.poker.v2.logging_utils import LOGS_V2_DIR, PokerV2Logger
from gop3.games.poker.v2.ocr_v2 import PokerOCRV2
from gop3.games.poker.v2.strategy_v2 import PokerStrategyEngineV2
from gop3.games.poker.v2.telemetry import PokerTelemetryExtractorV2


@dataclass
class FixtureComparisonRow:
    filename: str
    v1_cards: str
    v2_cards: str
    v1_opps: int
    v2_opps_pos: str
    pot_call: str
    v1_action: str
    v2_action: str


def replay_fixtures(
    fixture_paths: List[Path] | None = None,
    *,
    debug: bool = False,
    equity_samples: int = 3_000,
) -> List[FixtureComparisonRow]:
    """Evaluate both v1 and v2 on every screenshot and return comparison rows."""
    if fixture_paths is None:
        t_dir = PROJECT_ROOT / "tests" / "fixtures" / "poker_table"
        b_dir = PROJECT_ROOT / "tests" / "fixtures" / "poker_buttons"
        fixture_paths = sorted(t_dir.glob("*.png")) + sorted(b_dir.glob("*.png"))[:1]

    v1_ext = PokerTableExtractor(error_recorder=ErrorRecorder(LOGS_V2_DIR / "replay_v1_err"), debug=False)
    logger = PokerV2Logger(log_dir=LOGS_V2_DIR, debug=debug, console=debug, session_tag="replay")
    ocr_v2 = PokerOCRV2(reader=v1_ext.reader, logger=logger)
    telem_v2 = PokerTelemetryExtractorV2(ocr=ocr_v2, logger=logger)
    strat_v2 = PokerStrategyEngineV2(equity_samples=equity_samples, logger=logger, seed=42)

    rows: List[FixtureComparisonRow] = []
    try:
        for path in fixture_paths:
            img = cv.imread(str(path))
            if img is None:
                continue

            # --- Run v1 (mirroring runner.py lines 199-233) ---
            s1 = v1_ext.extract_state(img)
            b1 = [c for c in s1.board if c]
            v1_cards_str = f"{'/'.join(s1.hand)} | {' '.join(b1) if b1 else '-'}"
            if s1.pot is not None and s1.call_amount is not None and all(s1.hand) and len(set(s1.hand + b1)) == len(s1.hand) + len(b1):
                my_m1 = s1.my_money or 5000
                r1 = decide_action_pro(
                    hand=s1.hand,
                    board=s1.board,
                    opponents=s1.opponents,
                    pot_value=s1.pot,
                    call_value=s1.call_amount,
                    min_raise=800,
                    max_raise=40_000,
                    hero_stack=my_m1,
                    opp_stack=None,
                    simulation_module=v1_sim,
                    equity_samples=equity_samples,
                    continue_prob_fn=lambda r, n=s1.opponents: conservative_continue_prob(r, n),
                )
                ga1 = translate_strategy_to_game_action(
                    strategy_result=r1,
                    call_value=s1.call_amount,
                    pot_value=s1.pot,
                    min_raise=800,
                    max_raise=max(0, my_m1 - s1.call_amount),
                    hero_stack=my_m1,
                )
                p1 = f"[{ga1.raise_preset}]" if ga1.raise_preset else ""
                v1_act = f"{ga1.action.value.upper()} {ga1.amount}{p1}"
            else:
                v1_act = "INVALID/CRASH_GUARD"

            # --- Run v2 ---
            s2 = telem_v2.extract_full_state(img, record_on_failure=False)
            b2 = [c for c in s2.board if c]
            v2_cards_str = f"{'/'.join(s2.hand)} | {' '.join(b2) if b2 else '-'}"
            if s2.is_ready_for_decision:
                d2 = strat_v2.decide(s2)
                ga2 = d2.game_action
                p2 = f"[{ga2.raise_preset}]" if ga2.raise_preset else ""
                v2_act = f"{ga2.action.value.upper()} {ga2.amount}{p2} (EV={d2.best_ev:.0f})"
            else:
                v2_act = f"SKIP({';'.join(s2.validation_errors)})"

            rows.append(
                FixtureComparisonRow(
                    filename=path.name,
                    v1_cards=v1_cards_str,
                    v2_cards=v2_cards_str,
                    v1_opps=s1.opponents,
                    v2_opps_pos=f"{s2.opponents} ({s2.hero_position.value}, BB={s2.inferred_bb})",
                    pot_call=f"pot={s2.pot} call={s2.call_amount}",
                    v1_action=v1_act,
                    v2_action=v2_act,
                )
            )
    finally:
        logger.close()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay GOP3 fixture screenshots comparing Poker v1 vs v2.")
    parser.add_argument("--debug", action="store_true", help="Print verbose v2 debug logs.")
    parser.add_argument("--samples", type=int, default=3_000, help="Monte Carlo equity samples per query.")
    args = parser.parse_args()

    rows = replay_fixtures(debug=args.debug, equity_samples=args.samples)
    header = f"{'Fixture':<30} | {'v1 Cards':<21} | {'v2 Cards (Fixed)':<21} | {'v1->v2 Opps/Pos':<22} | {'v1 Action':<22} | {'v2 Action'}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.filename:<30} | {r.v1_cards:<21} | {r.v2_cards:<21} | "
            f"{r.v1_opps} -> {r.v2_opps_pos:<17} | {r.v1_action:<22} | {r.v2_action}"
        )


if __name__ == "__main__":
    main()
