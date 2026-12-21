# GOP3

Governor of Poker 3 (GOP3) AI Bot & Hand Analyzer.

## Environment Setup (Conda)

This project requires the `GOP` Conda environment (`C:\Users\allex\miniconda3\envs\GOP\python.exe`):

```bash
conda activate GOP

# Optional (fresh environment setup): install editable package + pytest
pip install -e ".[dev]"
```

Key requirements:
- **EasyOCR on GPU is mandatory** — `easyocr.Reader(["en"], gpu=True)` relies on CUDA-enabled PyTorch inside the `GOP` env for real-time table OCR. CPU fallback is significantly slower.
- **Game window resolution** — run Governor of Poker 3 in windowed mode at **`1624x942`**. All ROI coordinates in `gop3/config.py` and `gop3/games/poker/v2/telemetry.py` are calibrated to that window size.
- **Core dependencies** (see [pyproject.toml](pyproject.toml)): `opencv-python`, `numpy`, `pillow`, `easyocr`, `phevaluator`, `pygetwindow`, `pydirectinput`, `pytesseract`, and `pytest` (`[dev]`).

## Project Structure

```text
GOP3/
├── gop3/
│   ├── config.py                # Paths, Tesseract settings, and per-game ROI layouts
│   ├── core/
│   │   ├── capture.py           # Window discovery and BGR/gray screenshot capture
│   │   ├── input.py             # Shared mouse click/jitter helpers
│   │   ├── vision.py            # ROI cropping, template matching, SIFT similarity
│   │   ├── ocr.py               # Tesseract preprocessing, EasyOCR glue, and chip-string parser
│   │   └── errors.py            # Non-overwriting ErrorRecorder (game_window + ROI + JSON)
│   └── games/
│       ├── poker/
│       │   ├── v2/              # Modular Poker v2 engine (telemetry, OCR, card validator, ranges,
│       │   │                    #   equity, strategy, tracker, stocker, executor, arena, fixture tools,
│       │   │                    #   templates/dealer_puck.png, README.md)
│       │   └── ...              # Legacy v1 extractor, card classifier, Monte Carlo sim, EV strategy
│       ├── blackjack/           # Basic strategy + lazy EasyOCR extractor & runner
│       └── slots/               # Automated slot machine runner
├── scripts/                     # Dev helpers (card template capture, ROI coord picker)
├── tests/
│   ├── fixtures/
│   │   ├── blackjack/           # Screenshot cases named <player>_<dealer>[__<tag>].png
│   │   ├── poker_table/         # Screenshot cases named <myMoney>_<pot>_<call>[__<tag>].png
│   │   └── poker_v2/            # Real table screenshots + editable <name>.json sidecars
│   ├── poker_v2/                # v2 unit, integration, strategy, stocker, and real-fixture test suites
│   ├── test_blackjack_extraction.py
│   ├── test_poker_buttons.py
│   └── test_poker_extraction.py
├── cards_v2/                    # Card rank/value templates (incl. flop/value/T.png)
├── player_detection_imgs/       # Seated opponent card-back templates
├── resources/                   # UI templates and raw reference screenshots
├── logs/                        # Runtime session logs, JSONL decisions, --debug-turns, opponents_db.json (gitignored)
├── errors/                      # Collision-free ErrorRecorder / FailureCapture bundles & F9 captures (gitignored)
├── run_poker.py                 # Live Poker hand analyzer launcher (v2 default, v1 legacy)
├── run_blackjack.py             # Live Blackjack bot launcher
└── run_slots.py                 # Live Slot Machine bot launcher
```

## Running Bots

```bash
conda activate GOP

python run_poker.py       # Defaults to --engine v2 --mode cash_5max (with Profit Stocking ON)
python run_blackjack.py
python run_slots.py
```

### Poker v2 (Default Engine)

See [gop3/games/poker/v2/README.md](gop3/games/poker/v2/README.md) for the full module breakdown, Profit Stocking rationale, technical notes/quirks, live screenshot collection checklist, and detailed TODO roadmap.

```bash
conda activate GOP

# Safe shadow mode (full OCR/telemetry/EV logs, zero clicks)
python run_poker.py --engine v2 --mode cash_5max --debug --dry-run

# Auto-save F9-style fixture.png + annotated_preview.png + fixture.json (with decision) into logs/poker_v2/<date>/turns_<session>/ on every turn
python run_poker.py --engine v2 --mode cash_5max --debug --debug-turns --dry-run

# Live Cash 5-Max (Profit Stocking is ON by default at 2.5x after FOLD; pass --no-stock to disable)
python run_poker.py --engine v2 --mode cash_5max --debug
python run_poker.py --engine v2 --mode cash_5max --no-stock --debug
python run_poker.py --engine v2 --mode cash_5max --stock-mult 2.0 --stock-buyin 40000 --bb 800 --debug
python run_poker.py --engine v2 --mode cash_5max --stock-mult 2.5 --stock-immediate --debug

# Legacy v1 baseline
python run_poker.py --engine v1

# Replay saved fixtures (v1 vs v2), headless 5-Max arena, and F9 fixture promoter
python -m gop3.games.poker.v2.replay_fixtures
python -m gop3.games.poker.v2.arena --hands 500
python -m gop3.games.poker.v2.fixture_tools promote "<capture_folder>" --name <fixture_name>
```

#### Key `run_poker.py` Flags

| Flag | Default | Description |
|---|---|---|
| `--engine {v2,v1}` | `v2` | Strategy/telemetry engine (`v1` preserves the legacy baseline). |
| `--mode {cash_5max,spin_and_play,sit_n_go,royal_poker}` | `cash_5max` | GOP3 table mode profile. |
| `--dry-run` | `False` | Shadow mode (v2): full OCR, telemetry, and EV logging with zero clicks. |
| `--debug` | `False` | Verbose console logging (session `.log` file always records `DEBUG`). |
| `--debug-turns` | `False` | Auto-save `fixture.png`, `annotated_preview.png` (with decision banner), and `fixture.json` on every detected turn. |
| `--bb <int>` | Auto-infer | Fixed Big Blind chip override (omit to infer from preflop bet pills). |
| `--stock` / `--no-stock` | ON | Profit Stocking is enabled by default in v2; pass `--no-stock` to disable. |
| `--stock-mult <float>` | `2.5` | Profit Stocking target multiplier (e.g. `2.0` = `40k -> 80k`, `3.0` = `40k -> 120k`). |
| `--stock-buyin <int>` | Auto-detect | Fixed buy-in baseline (omit to record Hand #1 `my_money + hero_street_bet`). |
| `--stock-immediate` | `False` | Switch tables immediately on target instead of waiting for the next verified `FOLD`. |
| `--save-examples` | `False` | Auto-save every decision frame to `errors/poker_examples/`. |

## Testing Framework

Drop labeled Poker table screenshots (v1 extraction suite) into `tests/fixtures/poker_table/` using:

```text
<myMoney>_<pot>_<call>[__<optional_label>].png
```

Examples:
- `980000_40000_0__first.png` (`my_money=980000`, `pot=40000`, `call=0`)
- `10.6M_200k_check__flop.png` (`my_money=10600000`, `pot=200000`, `call=0`)
- `960000_200000_na__not_my_turn.png` (`call=None`)
- `500k_1.2M_allin__shove.png` (`call=500000`)

### Poker v2 Real-Table Fixtures (`tests/fixtures/poker_v2/`)

Pair any real screenshot `<name>.png` with an editable `<name>.json` sidecar (produced via `F9` or `--debug-turns` and promoted with `fixture_tools promote`). `tests/poker_v2/test_real_fixtures_suite.py` auto-discovers every pair and asserts **only non-null fields**.

Drop labeled Blackjack screenshots into `tests/fixtures/blackjack/` using:

```text
<playerTotal>_<dealerTotal>[__<optional_label>].png
```

Examples:
- `10_10__bj_image.png` (`player_total=10`, `is_soft=False`, `dealer_total=10`)
- `s18_10__soft.png` or `1-11_10__ace.png` (soft hands `is_soft=True`)
- `p12_3__pair.png` (`is_pair=True`)
- `sp12_3__aces.png` or `ps12_3__aces.png` (both `is_soft=True` and `is_pair=True`)

Run the test suite inside `conda activate GOP` (all 67 poker tests pass):

```bash
# Full repository test suite
pytest -v

# All Poker v2 tests (unit, strategy, stocker, real fixtures)
pytest tests/poker_v2/ -v

# Only real-screenshot Poker v2 OCR/telemetry/card fixtures
pytest tests/poker_v2/test_real_fixtures_suite.py -v

# Legacy v1 poker regression tests
pytest tests/test_poker_extraction.py tests/test_poker_buttons.py -v
```

## OCR Engine (Poker Table Extraction)

Poker table value extraction (my money, pot, call) is powered by **EasyOCR running on the NVIDIA GPU** (`gpu=True`), lazy-initialized inside `PokerTableExtractor` so importing the module stays light. Tesseract/pytesseract remains available but is not the poker extractor's engine.

Key operating points:

- **EasyOCR on GPU is mandatory** — run inside the `GOP` conda environment (`conda activate GOP`) where EasyOCR is installed with CUDA support. The extractor initializes `easyocr.Reader(["en"], gpu=True)`; if no GPU is available EasyOCR will fall back to CPU and be significantly slower.
- Detection threshold `text_threshold=0.3` is the tuned operating point. The failing tests were **not** a detection-threshold problem: EasyOCR already reads the correct digits. The failure was in `parse_chip_amount`, which rejected easyOCR output where `,` and `.` are used interchangeably as thousands separators (e.g. `3,051.478`, `57.728`, `20,.400`).
- `parse_chip_amount` now treats both `,` and `.` as thousands separators for whole chip amounts, while preserving genuine decimals for magnitude suffixes (`10.6M` → 10,600,000). Unparseable garbage still returns `None` and is recorded by `ErrorRecorder`.
- Poker v2 (`ocr_v2.py`) adds `raw_3x` seat-stack reading, same-line thousands-group token merging (e.g. `'39' + '600' -> '39,600'`), low-confidence noise filtering, and `ALL IN` badge OCR fallback.

## Error Capture

Whenever OCR or value parsing fails, `ErrorRecorder` writes a collision-free bundle to `errors/<category>/<YYYY-MM-DD>/<timestamp>_<stage>_<id>/` containing:
- `game_window.png` (original cropped game window image at the moment of error)
- `annotated_window.png` (Poker v2 `FailureCapture` overlay with ROIs, raw OCR strings, and button scores)
- `roi_crop.png` (cropped region of interest)
- `preprocessed.png` (thresholded/morphed image passed to OCR)
- `metadata.json` (ROI coordinates, raw OCR output, and error details)

## Roadmap / TODO Summary

- [x] **Cash / Saloon 5-Max (`cash_5max`)** — implemented, benchmarked (`+1,699 bb/100` vs v1), and tested (67/67 poker tests passing).
- [ ] **Spin & Play (`spin_and_play`)** — 3-max hyper-turbo strategy & tests.
- [ ] **Sit-n-Go (`sit_n_go`)** — 5-max escalating blinds, ICM bubble factor & tests.
- [ ] **Royal Poker (`royal_poker`)** — 20-card `T–A` deck strategy, equity & tests.

See the full checklist (including telemetry/ROI polish, remaining `F9` fixtures, and live stocking verification) in [gop3/games/poker/v2/README.md](gop3/games/poker/v2/README.md#todo--next-implementation-steps).
