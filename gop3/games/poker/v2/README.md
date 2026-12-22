# GOP3 Poker v2 (`gop3/games/poker/v2/`)

Modular upgrade package for **Governor of Poker 3** 5-player Texas Hold'em, engineered alongside v1 (`strategy.py`, `simulation.py`) for side-by-side benchmarking, profit locking ("stocking"), and transparent live diagnostics.

## Environment & Quick Start

- **Conda environment**: `conda activate GOP` (`C:\Users\allex\miniconda3\envs\GOP\python.exe`).
- **Fresh install**: `pip install -e ".[dev]"` (dependencies defined in [pyproject.toml](../../../../pyproject.toml)).
- **GPU EasyOCR**: CUDA-enabled PyTorch + `easyocr.Reader(["en"], gpu=True)` is required for real-time OCR performance.
- **Window size**: Governor of Poker 3 must run windowed at **`1624x942`** (all ROI boxes in `gop3/config.py` and `telemetry.py` are calibrated to this size).
- **True bankroll tracking**: reads the top-left `bank_balance` chip pill (`((208, 42), (372, 82))`) to compute `total_wealth` across auto top-ups. Opponent `name`/`title`/`level` OCR and `opponents_db.json` HUD tracking have been removed.

## Feature Modules

| Module | Responsibility |
|---|---|
| `logging_utils.py` | Dual-sink structured session logger (`.log` + `.jsonl` under `logs/poker_v2/`) for OCR raw detections/confidences, card match scores, seat telemetry, button template scores, click coordinates, and `FailureCapture` (`ErrorRecorder` bundles + `annotated_window.png` ROI overlays). |
| `modes.py` | Pluggable `GameMode` profiles (`CASH_5MAX` active default with linear Chip-EV, 52-card deck, and `rake_percent=0.07`; extensible profiles for `SPIN_AND_PLAY`, `SIT_N_GO`, and `ROYAL_POKER`). |
| `state.py` | Rich typed table & seat models (`Position`, `Street`, `OpponentAction`, `SeatTelemetry`, `RichTableState`) with `bank_balance`, `total_wealth`, `hero_eligible_pot` side-pot capping, `pot_odds`, SPR, effective stack, and validation diagnostics. |
| `ocr_v2.py` | Multi-pass GPU EasyOCR reader returning `OCRReadResult` with `extract_bank_balance()`, per-token confidence scores, fallback preprocessing, same-line thousands-group merging, confidence noise filtering, and automatic failure screenshot bundles. |
| `executor_v2.py` | True-center button template scanner (plus custom click offsets like the three vertical dots `⋮` inside `settings_button.png`), verified multi-step click flows (`fold`, `check`, `call`, `call_all_in`, `raise` presets + `confirm`, `all_in`), post-click turn-exit verification, and failure capture. |
| `card_validator.py` | Syntax/duplicate/street cardinality checks, `cards_v2` loading (including `cards_v2/flop/value/T.png` and hole-card `c`↔`s` suit correction), `min(B,G,R)` + `6px` white-padded matching, bottom-right 2D mini-card cross-validation, and GOP3 hand-rank badge (`HIGH CARD`, `PAIR`, etc.) sanity gate. |
| `telemetry.py` | Visual table context: top-left `bank_balance` extraction, seat nameplate occupancy (fast `level_badge` red-pixel check preventing empty-chair ghost cards), `(D)` dealer button detection, per-seat stacks, street bet pills, action badges (`FOLD`/`CHECK`/`CALL`/`RAISE`/`ALL IN` with OCR-typo & stack-0 fallback), and automatic `BB` inference. |
| `ranges.py` | 169 canonical starting hands, 1,326 dead-card-filtered combos, 5-max deep & 10–15 BB short-stack preflop push/fold & linear value-open charts, action-conditioned villain ranges, `WeightedComboRange`, and postflop board-connected range filtering (`filter_range_for_board_action`). |
| `board_texture.py` | Board wetness, monotone/flush-draw/paired/connectedness metrics, draw out counting, nut-blocker detection, and Hero hand role classification. |
| `equity.py` | Fast preflop equity lookup, range-weighted flop/turn Monte Carlo, exact river combinatorial enumerator (supporting `HandRange`, `WeightedComboRange`, and pre-weighted `(combos, probs)` tuples), multiway `1/(m+1)` split-pot math, and short-stack side-pot caps. |
| `strategy_v2.py` | Pot-scale-invariant calling-station fold-equity model (floor `>= 0.22`), 10–15 BB short-stack preflop mode (`effective_stack_bb <= 15.0`), board-connected postflop range narrowing, `hero_eligible_pot` main-pot EV, conditional "equity-when-called", equity realization (`R_eq`), position & SPR adjustments, `CASH_5MAX` default rake (`0.07`), postflop value-bet sizing (`3/4 pot` / `pot` on wet/dynamic boards), postflop `ALL_IN` gating (no shoves with `AIR`, `WEAK_DRAW`, or `BLUFF_CATCHER`), and direct evaluation of exact GOP3 preset buttons. |
| `tracker.py` | Multi-frame `HandTracker` (hand boundaries, street transitions, preflop `BB` carry-forward, `table_bb` fixed override, `reset_table_context()` on table switch, PFR & Hero initiative, true `total_wealth` PnL across auto top-ups, rolling `session_bb_per_100`, `hand_result` JSONL logging with empirical rake estimate, and session stop-loss check). |
| `stocker.py` | Profit-locking ("Auto-Ratchet") table switcher (`TableStocker`): locks Hand #1 buy-in baseline, plays out `+EV` hands first, and executes the 4-click table switch (`settings` → `leave` → `switch_table` → `play`) after a verified `FOLD`. |
| `fixture_tools.py` | Live `F9` fixture bundle capture (`fixture.png` + `annotated_preview.png` + editable `fixture.json` sidecar) and one-command promoter into `tests/fixtures/poker_v2/`. |
| `arena.py` / `replay_fixtures.py` | Headless 5-max duplicate-deck simulator (`bb/100` benchmark vs v1 & realistic GOP3 calling-station/shover archetypes, defaulting to `--stack-bbs 10 --rake 0.07`) and real screenshot side-by-side replay tool. |

## Commands Reference

Run inside the `GOP` conda environment (`conda activate GOP`):

```bash
# 1. Shadow / dry-run live mode (full OCR, telemetry, EV logs, NO clicks; press F9 anytime to save a fixture)
python run_poker.py --engine v2 --mode cash_5max --debug --dry-run

#    Same, plus auto-save F9-style annotated_preview.png + fixture.png + fixture.json (with decision) on every turn:
python run_poker.py --engine v2 --mode cash_5max --debug --debug-turns --dry-run

# 2. Live Cash / Saloon 5-Max play (Profit Stocking is ON by default at 2.5x)
python run_poker.py --engine v2 --mode cash_5max --debug

#    Disable Profit Stocking, override Big Blind, or set session stop-loss (in buy-ins; 0 disables):
python run_poker.py --engine v2 --mode cash_5max --no-stock --debug
python run_poker.py --engine v2 --mode cash_5max --bb 800 --debug
python run_poker.py --engine v2 --mode cash_5max --stop-loss-bi 15 --debug

#    Strict double-up (e.g. 40k -> 80k) or 3x (40k -> 120k) with fixed buy-in:
python run_poker.py --engine v2 --mode cash_5max --stock-mult 2.0 --stock-buyin 40000 --debug
python run_poker.py --engine v2 --mode cash_5max --stock-mult 3.0 --stock-buyin 40000 --debug

#    Switch immediately when target is reached (default waits for next verified FOLD):
python run_poker.py --engine v2 --mode cash_5max --stock-mult 2.5 --stock-immediate --debug

#    Save every decision frame under errors/poker_examples/:
python run_poker.py --engine v2 --mode cash_5max --save-examples --debug

# 3. Legacy v1 baseline
python run_poker.py --engine v1

# 4. Side-by-side replay diff (v1 vs v2) across saved screenshots
python -m gop3.games.poker.v2.replay_fixtures --samples 3000

# 5. Headless 5-Max Cash Arena benchmark (duplicate-deck bb/100; defaults to 10 BB stack & 7% rake)
python -m gop3.games.poker.v2.arena --hands 500 --stack-bbs 10 --rake 0.07 --seed 42

# 6. Promote an F9 capture bundle (or error bundle / raw PNG) into tests/fixtures/poker_v2/
python -m gop3.games.poker.v2.fixture_tools promote "errors/poker_v2_captures/<date>/<bundle>" --name empty_seat0_dealer2_river

# 7. Run pytest suites (67/67 poker tests passing)
pytest tests/poker_v2/ -v
pytest tests/poker_v2/test_real_fixtures_suite.py -v
pytest tests/test_poker_extraction.py tests/test_poker_buttons.py -v
pytest -v
```

## Important Technical Notes & Known Quirks (For Future Sessions)

- **5-Max Seat Ring (Clockwise)**: `Seat 3 (Bottom-Left) → Seat 0 (Top-Left) → Seat 1 (Top-Right) → Seat 2 (Bottom-Right) → Seat 4 (Hero)`.
- **Hero Position vs. Dealer `(D)`**:
  - Possible `Position` values: `BTN`, `SB`, `BB`, `UTG`, `CO`, and `UNKNOWN` (when `(D)` is not detected).
  - Empty seats are skipped and positions are assigned clockwise from `(D)` by occupied table size: **5-max** `(BTN, SB, BB, UTG, CO)`, **4-max** `(BTN, SB, BB, CO)`, **3-max** `(BTN, SB, BB)`, **2-max / HU** `(BTN, BB)`.
  - Full 5-max mapping: `D=4 → BTN`, `D=2 → SB`, `D=1 → BB`, `D=0 → UTG`, `D=3 → CO`.
  - `detect_dealer_seat` runs a **table-wide** template search (`DEALER_TABLE_SEARCH_ROI = ((340, 200), (1300, 700))`) and assigns the peak to the nearest seat anchor (`<= 220px`), so `(D)` detection is resilient to per-seat or theme shifts.
- **Swapped Hole-Card Suit Templates**: `cards_v2/left/rank/` and `cards_v2/right/rank/` have `c.png` (Spade image) and `s.png` (Club image) **swapped**, whereas `cards_v2/flop/rank/` is normal. `card_validator.py` applies `HOLE_CARD_SUIT_REMAP` (`c ↔ s`) automatically so v1 assets remain untouched.
- **Board `10` Template & Red-on-Red Contrast**: `cards_v2/flop/value/T.png` is installed (non-1-char filenames are ignored). `card_validator.py` uses `min(B,G,R)` ink contrast + `6px` white border padding + RGB red/black suit filtering + GOP3 hand-rank badge sanity checking (e.g. fixing red `3♦` turn match from `0.667` to `0.998`).
- **Seat Stack & Action Badge OCR**:
  - `read_chip_roi` (used for `my_money`, `pot`, `seat{sid}_stack`, and `seat{sid}_bet`) uses a unified **upscale-3x-first** multi-pass pipeline: `raw_3x` → `p95` adaptive binary (`bw95_3x`, avoiding 1x blur/morph distortion and 1px bright border skew on dimmed folded seats) → `otsu_3x`.
  - `read_chip_roi` uses quality-scored multi-pass consensus (`_score_chip_candidate` + `_select_best_chip_candidate`): it short-circuits on Pass 1 only when the read is clean (`conf >= 0.85`, valid thousands grouping or `1..3`-digit `K`/`M`/`B` suffix format, no leading zero, no unmerged high-conf sibling). Across multiple passes, valid candidates (`score >= 0.50`) receive a `+0.50` consensus bonus per additional agreeing pass so two agreeing reads beat a single outlier pass that dropped a digit (e.g. `3,316,000` vs `316,000`), while malformed reads (`score < 0.50`, e.g. dropped-decimal `'28035M'`) never get consensus bonuses. It also penalizes `>= 4` integer digits before `K`/`M`/`B` caused by thresholded decimal-dot loss (e.g. `'2.8035M' → '28035M'`).
  - `ocr_v2.py` merges same-line split thousands groups via `_merge_adjacent_chip_tokens` including 4-digit left groups (e.g. `'1236' + '083' → '1236,083'`), drops `<0.25` noise boxes and tiny low-confidence comma debris (`height < 0.45 * max_h` and `conf < 0.45`), and filters `<0.35` detections whenever any candidate has `≥0.45` confidence.
  - `_has_bet_pill_graphic` uses contrast (`p98 - p2 >= 90` and `std >= 22`) so red `ALL IN` and dimmed `FOLD` bet pills are read while flat table felt is skipped.
  - `parse_opponent_action_badge` tolerates OCR misreads of `ALL IN` (`ALIIN`, `ALLYN`, etc.) plus a fallback inferring `ALL_IN` when `has_cards and stack == 0 and bet > 0`.
- **Empty-Chair Pre-Filter**: `telemetry.py` checks nameplate white-text density (`white160 > 0.08`) or red level badge (`r - g > 70`) so ghost cards left on vacated chairs are never counted as live opponents.
- **Three-Dots Menu Offset**: `resources/settings_button.png` (`144x65`) contains both the three vertical dots (`⋮`, left) and the exit door (right); `executor_v2.py` clicks `(34, 30)` explicitly.
- **Strategy & Arena Fixes Already In**: `hero_eligible_pot` side-pot capping for `pot_odds` and main-pot EV, `CASH_5MAX` default rake (`rake_percent=0.07`, `rake_cap=None` on `ModeProfile`), GOP3 calling-station continue-probability floor (`>= 0.22` with softer overbet decay), 10–15 BB short-stack preflop push/fold & linear value-open charts (prioritizing pairs & dominating high cards over low suited connectors), board-connected postflop range narrowing (`filter_range_for_board_action` wired into Flop/Turn MC and exact River equity), GOP3 postflop value-bet sizing (`3/4 pot` / `pot` on wet/dynamic boards), postflop `ALL_IN` gating (blocking `AIR`, `WEAK_DRAW`, and `BLUFF_CATCHER` shoves; allowing `NUT_VALUE`, `STRONG_VALUE`, `COMBO_DRAW`, or high-equity `STRONG_DRAW`), removed dead duplicate `compute_layered_side_pot_ev` pass, conditional "equity-when-called", unfoldable all-in villain handling, exact river enumerator, `arena.py` defaults `--stack-bbs 10 --rake 0.07` with realistic calling-station/shover archetypes, and `reset_table_context()` on table switch.
- **Git Hygiene**: `logs/` and `errors/` are gitignored; keep legacy v1 files and tests untouched for baseline comparison.

## Profit Stocking ("Auto-Ratchet") Strategy

Profit Stocking is **ON by default** in v2 (`--stock-mult 2.5`; pass `--no-stock` to disable).

- **Why `2.5x` is the default sweet spot**:
  - **Too low (`< 1.8x`)**: forfeits deep-stack value coverage against `1x–2x` recreational opponents and pays ~8s of lobby transition downtime too often.
  - **Too high (`> 3x–5x`)**: exposes accumulated profits to a single deep-stack cooler (set-over-set, `KK` vs `AA`) because variance scales with stack².
  - **`2.5x` (default)** (e.g. `40k -> 100k`, stashing `+60k` profit) covers typical fish stacks cleanly while locking profit regularly. Use `--stock-mult 2.0` for strict double-up stashing (`40k -> 80k`) or `--stock-mult 3.0` for deeper stack coverage (`40k -> 120k`).
- **Hand #1 baseline**: Automatically records `my_money + hero_street_bet` on the first valid turn of each table (or uses `--stock-buyin` if explicitly provided).
- **Safe post-fold exit timing**: Once `my_money >= baseline * multiplier`, the stocker arms and **finishes playing any live hand** (never abandons posted blinds on a `CHECK`, and never folds `AA`/`KK`). As soon as Strategy v2 chooses `FOLD` (preflop, flop, turn, or river), the runner **clicks and verifies `FOLD` first** so we are out of the hand with 0 extra chips lost, then runs the 4-click table switch:
  1. `settings_button.png` — clicks the **three vertical dots (`⋮`)** at offset `(34, 30)` (not the center gap or right exit door).
  2. `leave_button.png` — opens the leave dialog.
  3. `switch_table_button.png` — moves to a fresh table.
  4. `play_button.png` — sits back down with your default buy-in + auto top-up settings.
- **Safety**: Every step polls up to `step_timeout` (`8s`). If any screen stalls or misses its button, `FailureCapture` saves a full annotated bundle under `errors/poker_v2/` without losing the screenshot.

## Live Screenshot Collection Checklist (~14 High-Value Frames)

Press **`F9`** anytime during a live `--dry-run` or active v2 session. Each press saves a self-contained folder under `errors/poker_v2_captures/<YYYY-MM-DD>/<timestamp>_<street>_<pos>/` containing:
- `fixture.png` — clean raw capture
- `annotated_preview.png` — visual ROI overlay of what v2 read (check this first at a glance!)
- `fixture.json` — pre-filled ground-truth sidecar ready to edit

Then promote any useful frame with:
```bash
python -m gop3.games.poker.v2.fixture_tools promote "<capture_folder>" --name <descriptive_name>
```
`tests/poker_v2/test_real_fixtures_suite.py` auto-discovers every `<name>.png` + `<name>.json` pair in `tests/fixtures/poker_v2/` and asserts **only non-null fields** — delete or set to `null` any field you don't care to test on that screenshot.

### Target Frames to Gather (Skip Redundant Pot/Money Variants)

Current verified fixtures in `tests/fixtures/poker_v2/`: `200k_1.png`, `200k_2.png`, `200k_3.png`, `50k_bb1.png`, `50k_bb2.png`, `50k_bb3.png`, `50k_bb4.png`, `50k_bb5.png`, `seat0_all_in.png`, `seat1_39600.png`, `seat1_stack_112500.png`, `seat2_stack_0.png`.

1. **Empty chairs**:
   - [ ] Seat 0 (Top-Left) empty chair
   - [x] Seat 1 (Top-Right) empty chair *(covered in `3051478_400000_0.png`)*
   - [ ] Seat 2 (Bottom-Right) empty chair
   - [x] Seat 3 (Bottom-Left) empty chair *(covered in `seat1_39600.png`)*
2. **Dealer `(D)` puck** *(all 5 seats now covered)*:
   - [x] Dealer `(D)` at Seat 0 (Top-Left) *(covered in `50k_bb4.png` & `seat1_39600.png`)*
   - [x] Dealer `(D)` at Seat 2 (Bottom-Right) *(covered in `50k_bb5.png`)*
3. **Street & action UI gaps**:
   - [ ] 1–2 **River** (5-card board) frames
   - [ ] 1 open **Raise / Bet drawer** frame showing `1/2`, `3/4`, `POT`, `ALL IN` presets (and confirm button if shown)
   - [x] 1 preflop **`CALL ALL IN`** facing-shove frame *(covered in `seat0_all_in.png` & `seat2_stack_0.png`)*
   - [x] 1 frame with `K`/`M` abbreviated opponent stack or bet pill *(covered in `200k_1.png`: `2.8035M`, `9.962242M`)*
4. **Stocking menu transitions** *(verify all 4 button templates on real backgrounds)*:
   - [ ] Right after clicking three dots (`LEAVE` visible)
   - [ ] Right after clicking `LEAVE` (`SWITCH TABLE` visible)
   - [ ] Buy-in / seat-in popup (`PLAY` visible)

## Observability & Failure Bundles

- **Session Logs**: Written to `logs/poker_v2/<YYYY-MM-DD>/session_<timestamp>.log` (`DEBUG` level) and `decisions_<timestamp>.jsonl` (includes `decision`, `hand_result`, and `stop_loss` events).
- **Removed HUD DB**: `OpponentHUDStore` / `opponents_db.json` and `seat.name`/`seat.title`/`seat.level` OCR were removed to save 8 EasyOCR calls per turn and avoid noisy player-ID tracking.
- **Per-Turn Debug Snapshots (`--debug-turns`)**: When enabled, every detected turn (whenever the `FOLD` button is visible — whether acted, skipped as invalid, or switched by stocking) saves a folder under `logs/poker_v2/<YYYY-MM-DD>/turns_<session_id>/<turn>_<time>_<street>_<pos>_<action>/` containing `fixture.png`, `annotated_preview.png` (with a top-left decision banner), and `fixture.json` (all F9 telemetry fields plus a `decision` block with action, EV, preset EVs, execution report, and validation errors).
- **Failure Screenshots**: Whenever OCR parsing fails, confidence drops below threshold, cards fail validation, an expected UI button is missing, a post-click screen check stays stuck, or a stocking switch times out, `FailureCapture` saves a collision-free bundle under `errors/poker_v2/<YYYY-MM-DD>/<timestamp>_<stage>_<id>/` containing:
  - `game_window.png` (raw captured frame)
  - `annotated_window.png` (visual overlay of ROIs, raw OCR strings, and button scores)
  - `roi_crop.png` & `preprocessed.png`
  - `metadata.json` (structured diagnostics, raw detections, scores, and traceback/context)

## TODO — Next Implementation Steps

### 1. Game Mode Strategies & Testing
- [x] **Cash / Saloon 5-Max (`cash_5max`)** — linear Chip-EV, 5-max deep & 10–15 BB short-stack charts, board-connected postflop range narrowing, Profit Stocking, realistic 10 BB / 7% rake arena benchmark, and full pytest suite.
- [ ] **Deep-stack (20–50+ BB) buy-in strategy adaptation** — dedicated medium/deep-stack preflop 3-bet/4-bet polarization, set-mining implied odds tuning, and multi-street geometric postflop bet-sizing plans for buy-ins beyond 10–15 BB.
- [ ] **Spin & Play (`spin_and_play`)** — 3-max hyper-turbo seating/positions (`BTN`/`SB`/`BB`), short-stack Nash push/fold & limp/iso charts (`<= 15 BB`), escalating blinds, multiplier/winner-take-all adjustments, plus unit tests and 3-max arena benchmark.
- [ ] **Sit-n-Go (`sit_n_go`)** — 5-max escalating blinds, ICM bubble factor & survival risk-aversion model (payout structure aware), stack-preservation adjustments near bubble, plus unit tests and SNG tournament simulator tests.
- [ ] **Royal Poker (`royal_poker`)** — 20-card deck (`T, J, Q, K, A` only), adjusted hand rankings / exact combinatorial equity engine, Royal-specific preflop ranges and postflop sizing, plus unit tests and Royal arena benchmark.

### 2. Vision, Telemetry & Live Polish
- [x] **Calibrate Seat 0 `(D)` dealer puck ROI** — calibrated all 5 seat `dealer_zone` anchors and replaced per-box search with generalized table-wide search + nearest-seat anchor assignment (`50k_bb4.png`, `50k_bb5.png`).
- [ ] **Collect & promote remaining `F9` real-table fixtures** — empty Seats 0 & 2, River 5-card boards, open Raise preset drawer, `K`/`M` opponent stacks, and stocking menu transitions.
- [ ] **Live end-to-end verification of Profit Stocking** — verify the full 4-click table switch (`settings -> leave -> switch_table -> play`) on a live table.
- [ ] **Empirical fold-equity / strategy calibrator** — offline script fitting `continue_prob` & empirical rake % from accumulated `logs/poker_v2/*/decisions_*.jsonl` (`decision` + `hand_result` events).
