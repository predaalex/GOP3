"""GOP3 Poker v2 — Modular telemetry, range-aware simulation, multi-mode strategy, and observability."""

from gop3.games.poker.v2.board_texture import BoardAnalysis, HandRole, analyze_board_and_hand
from gop3.games.poker.v2.card_validator import CardValidationReport, PokerCardValidatorV2
from gop3.games.poker.v2.equity import EquityEstimate, compute_layered_side_pot_ev, estimate_range_equity
from gop3.games.poker.v2.executor_v2 import ButtonScanner, ExecutionReport, PokerActionExecutorV2
from gop3.games.poker.v2.fixture_tools import capture_f9_fixture_bundle, promote_fixture
from gop3.games.poker.v2.logging_utils import (
    FailureCapture,
    PokerV2Logger,
    ROIAnnotation,
    annotate_game_window,
)
from gop3.games.poker.v2.modes import GameMode, ModeProfile, get_mode_profile
from gop3.games.poker.v2.ocr_v2 import OCRReadResult, PokerOCRV2
from gop3.games.poker.v2.ranges import HandRange, build_opponent_range, canonicalize_starting_hand
from gop3.games.poker.v2.runner_v2 import PokerBotSessionV2, run_v2
from gop3.games.poker.v2.state import (
    HERO_SEAT_ID,
    OpponentAction,
    Position,
    RichTableState,
    SeatTelemetry,
    Street,
    infer_street,
    is_valid_card_code,
)
from gop3.games.poker.v2.stocker import DEFAULT_STOCK_MULTIPLIER, StockSwitchReport, TableStocker
from gop3.games.poker.v2.strategy_v2 import PokerStrategyEngineV2, StrategyDecisionV2
from gop3.games.poker.v2.telemetry import PokerTelemetryExtractorV2
from gop3.games.poker.v2.tracker import HandTracker, OpponentHUDStore

__all__ = [
    "BoardAnalysis",
    "ButtonScanner",
    "CardValidationReport",
    "DEFAULT_STOCK_MULTIPLIER",
    "EquityEstimate",
    "ExecutionReport",
    "FailureCapture",
    "GameMode",
    "HERO_SEAT_ID",
    "HandRange",
    "HandRole",
    "HandTracker",
    "ModeProfile",
    "OCRReadResult",
    "OpponentAction",
    "OpponentHUDStore",
    "PokerActionExecutorV2",
    "PokerBotSessionV2",
    "PokerCardValidatorV2",
    "PokerOCRV2",
    "PokerStrategyEngineV2",
    "PokerTelemetryExtractorV2",
    "PokerV2Logger",
    "Position",
    "ROIAnnotation",
    "RichTableState",
    "SeatTelemetry",
    "StockSwitchReport",
    "StrategyDecisionV2",
    "Street",
    "TableStocker",
    "analyze_board_and_hand",
    "annotate_game_window",
    "build_opponent_range",
    "canonicalize_starting_hand",
    "capture_f9_fixture_bundle",
    "compute_layered_side_pot_ev",
    "estimate_range_equity",
    "get_mode_profile",
    "infer_street",
    "is_valid_card_code",
    "promote_fixture",
    "run_v2",
]
