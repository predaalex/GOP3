# GOP3 Poker v2 (`gop3/games/poker/v2/`)

Modular upgrade package for **Governor of Poker 3** 5-player Texas Hold'em, engineered alongside v1 (`strategy.py`, `simulation.py`) for side-by-side benchmarking, profit locking ("stocking"), and transparent live diagnostics.

## Feature Modules

| Module | Responsibility |
|---|---|
| `logging_utils.py` | Dual-sink structured session logger (`.log` + `.jsonl` under `logs/poker_v2/`) for OCR raw detections/confidences, card match scores, seat telemetry, button template scores, click coordinates, and `FailureCapture` (`ErrorRecorder` bundles + `annotated_window.png` ROI overlays). |
| `modes.py` | Pluggable `GameMode` profiles (`CASH_5MAX` active default with linear Chip-EV & 52-card deck; extensible profiles for `SPIN_AND_PLAY`, `SIT_N_GO`, and `ROYAL_POKER`). |
| `state.py` | Rich typed table & seat models (`Position`, `Street`, `OpponentAction`, `SeatTelemetry`, `RichTableState`) with SPR, effective stack, and validation diagnostics. |
| `ocr_v2.py` | Multi-pass GPU EasyOCR reader returning `OCRReadResult` with per-token confidence scores, fallback preprocessing, and automatic failure screenshot bundles. |
| `executor_v2.py` | True-center button template scanner (plus custom click offsets like the three vertical dots `⋮` inside `settings_button.png`), verified multi-step click flows (`fold`, `check`, `call`, `call_all_in`, `raise` presets + `confirm`, `all_in`), post-click turn-exit verification, and failure capture. |
| `card_validator.py` | Syntax/duplicate/street cardinality checks, `cards_v2` loading (including `cards_v2/flop/value/T.png` and hole-card `c`↔`s` suit correction), bottom-right 2D mini-card cross-validation, and GOP3 hand-rank badge (`HIGH CARD`, `PAIR`, etc.) sanity gate. |
| `telemetry.py` | Visual table context: seat nameplate occupancy (preventing empty-chair ghost cards), `(D)` dealer button detection, per-seat stacks, street bet pills, action badges (`FOLD`/`CHECK`/`CALL`/`RAISE`/`ALL IN`), and automatic `BB` inference. |
| `ranges.py` | 169 canonical starting hands, 1,326 dead-card-filtered combos, 5-max position preflop charts, action-conditioned villain ranges, and top-`p_cont` range slicing. |
| `board_texture.py` | Board wetness, monotone/flush-draw/paired/connectedness metrics, draw out counting, nut-blocker detection, and Hero hand role classification. |
| `equity.py` | Fast preflop equity lookup, range-weighted flop/turn Monte Carlo, exact river combinatorial enumerator, multiway `1/(m+1)` split-pot math, and short-stack side-pot caps. |
| `strategy_v2.py` | Pot-scale-invariant fold-equity model, conditional "equity-when-called", equity realization (`R_eq`), position & SPR adjustments, geometric `SPR <= 2.5` shove gating, and direct evaluation of exact GOP3 preset buttons. |
| `tracker.py` | Multi-frame `HandTracker` (hand boundaries, street transitions, preflop `BB` carry-forward, PFR & Hero initiative) and persistent `OpponentHUDStore` (`VPIP`, `PFR`, `AF`, `Fold-to-Bet`). |
| `stocker.py` | Profit-locking ("Auto-Ratchet") table switcher (`TableStocker`): locks Hand #1 buy-in baseline, plays out `+EV` hands first, and executes the 4-click table switch (`settings` → `leave` → `switch_table` → `play`) on the next zero-EV preflop fold. |
| `fixture_tools.py` | Live `F9` fixture bundle capture (`fixture.png` + `annotated_preview.png` + editable `fixture.json` sidecar) and one-command promoter into `tests/fixtures/poker_v2/`. |
| `arena.py` / `replay_fixtures.py` | Headless 5-max duplicate-deck simulator (`bb/100` benchmark vs v1 & GOP3 archetypes) and real screenshot side-by-side replay tool. |

## Commands Reference

Run inside the `GOP` conda environment (`conda activate GOP`):

```bash
# 1. Shadow / dry-run live mode (full OCR, telemetry, EV logs, NO clicks)
python run_poker.py --engine v2 --mode cash_5max --debug --dry-run

#    Same, plus auto-save F9-style annotated_preview.png + fixture.png + fixture.json (with decision) on every turn:
python run_poker.py --engine v2 --mode cash_5max --debug --debug-turns --dry-run

# 2. Live Cash / Saloon 5-Max play (Profit Stocking is ON by default at 2.5x; pass --no-stock to disable)
python run_poker.py --engine v2 --mode cash_5max --debug

#    Strict double-up (e.g. 40k -> 80k) or 3x (40k -> 120k) with fixed buy-in:
python run_poker.py --engine v2 --mode cash_5max --stock-mult 2.0 --stock-buyin 40000 --debug
python run_poker.py --engine v2 --mode cash_5max --stock-mult 3.0 --stock-buyin 40000 --debug

#    Switch immediately when target is reached (default waits for next 0-EV preflop FOLD):
python run_poker.py --engine v2 --mode cash_5max --stock-mult 2.5 --stock-immediate --debug

# 3. Legacy v1 baseline
python run_poker.py --engine v1

# 4. Side-by-side replay diff (v1 vs v2) across saved screenshots
python -m gop3.games.poker.v2.replay_fixtures --samples 3000

# 5. Headless 5-Max Cash Arena benchmark (duplicate-deck bb/100)
python -m gop3.games.poker.v2.arena --hands 500 --seed 42

# 6. Promote an F9 capture bundle (or error bundle / raw PNG) into tests/fixtures/poker_v2/
python -m gop3.games.poker.v2.fixture_tools promote "errors/poker_v2_captures/<date>/<bundle>" --name empty_seat0_dealer2_river

# 7. Run pytest suites
pytest tests/poker_v2/ -v
pytest -v
```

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

1. **Empty chairs** *(Seat 1 top-right already covered in `3051478_400000_0.png`)*:
   - [ ] Seat 0 (Top-Left) empty chair
   - [ ] Seat 2 (Bottom-Right) empty chair
   - [ ] Seat 3 (Bottom-Left) empty chair
2. **Dealer `(D)` puck** *(Seats 1, 3, and Hero already covered)*:
   - [ ] Dealer `(D)` at Seat 0 (Top-Left)
   - [ ] Dealer `(D)` at Seat 2 (Bottom-Right)
3. **Street & action UI gaps**:
   - [ ] 1–2 **River** (5-card board) frames
   - [ ] 1 open **Raise / Bet drawer** frame showing `1/2`, `3/4`, `POT`, `ALL IN` presets (and confirm button if shown)
   - [ ] 1 preflop **`CALL ALL IN`** facing-shove frame
   - [ ] 1 frame with `K`/`M` abbreviated opponent stack or bet pill (e.g. `1.2M`, `250K`)
4. **Stocking menu transitions** *(verify all 4 button templates on real backgrounds)*:
   - [ ] Right after clicking three dots (`LEAVE` visible)
   - [ ] Right after clicking `LEAVE` (`SWITCH TABLE` visible)
   - [ ] Buy-in / seat-in popup (`PLAY` visible)

## Observability & Failure Bundles

- **Session Logs**: Written to `logs/poker_v2/<YYYY-MM-DD>/session_<timestamp>.log` (`DEBUG` level) and `decisions_<timestamp>.jsonl`.
- **Per-Turn Debug Snapshots (`--debug-turns`)**: When enabled, every detected turn (whenever the `FOLD` button is visible — whether acted, skipped as invalid, or switched by stocking) saves a folder under `logs/poker_v2/<YYYY-MM-DD>/turns_<session_id>/<turn>_<time>_<street>_<pos>_<action>/` containing `fixture.png`, `annotated_preview.png` (with a top-left decision banner), and `fixture.json` (all F9 telemetry fields plus a `decision` block with action, EV, preset EVs, execution report, and validation errors).
- **Failure Screenshots**: Whenever OCR parsing fails, confidence drops below threshold, cards fail validation, an expected UI button is missing, a post-click screen check stays stuck, or a stocking switch times out, `FailureCapture` saves a collision-free bundle under `errors/poker_v2/<YYYY-MM-DD>/<timestamp>_<stage>_<id>/` containing:
  - `game_window.png` (raw captured frame)
  - `annotated_window.png` (visual overlay of ROIs, raw OCR strings, and button scores)
  - `roi_crop.png` & `preprocessed.png`
  - `metadata.json` (structured diagnostics, raw detections, scores, and traceback/context)
