# GOP3

Governor of Poker 3 (GOP3) AI Bot & Hand Analyzer.

## Project Structure

```text
GOP3/
├── gop3/
│   ├── config.py                # Paths, Tesseract settings, and per-game ROI layouts
│   ├── core/
│   │   ├── capture.py           # Window discovery and BGR/gray screenshot capture
│   │   ├── input.py             # Shared mouse click/jitter helpers
│   │   ├── vision.py            # ROI cropping, template matching, SIFT similarity
│   │   ├── ocr.py               # Tesseract preprocessing & chip-string parser
│   │   └── errors.py            # Non-overwriting ErrorRecorder (game_window + ROI + JSON)
│   └── games/
│       ├── poker/               # Table extractor, card classifier, Monte Carlo sim, EV strategy
│       ├── blackjack/           # Basic strategy + lazy EasyOCR extractor & runner
│       └── slots/               # Automated slot machine runner
├── scripts/                     # Dev helpers (card template capture, ROI coord picker)
├── tests/
│   ├── fixtures/
│   │   ├── blackjack/           # Screenshot cases named <player>_<dealer>[__<tag>].png
│   │   └── poker_table/         # Screenshot cases named <myMoney>_<pot>_<call>[__<tag>].png
│   ├── test_blackjack_extraction.py
│   └── test_poker_extraction.py
├── cards_v2/                    # Card rank/value templates
├── player_detection_imgs/       # Seated opponent card-back templates
├── resources/                   # UI templates and raw reference screenshots
├── run_poker.py                 # Live Poker hand analyzer launcher
├── run_blackjack.py             # Live Blackjack bot launcher
└── run_slots.py                 # Live Slot Machine bot launcher
```

## Running Bots

```bash
python run_poker.py
python run_blackjack.py
python run_slots.py
```

## Testing Framework

Drop labeled Poker table screenshots into `tests/fixtures/poker_table/` using:

```text
<myMoney>_<pot>_<call>[__<optional_label>].png
```

Examples:
- `980000_40000_0__first.png` (`my_money=980000`, `pot=40000`, `call=0`)
- `10.6M_200k_check__flop.png` (`my_money=10600000`, `pot=200000`, `call=0`)
- `960000_200000_na__not_my_turn.png` (`call=None`)
- `500k_1.2M_allin__shove.png` (`call=500000`)

Drop labeled Blackjack screenshots into `tests/fixtures/blackjack/` using:

```text
<playerTotal>_<dealerTotal>[__<optional_label>].png
```

Examples:
- `10_10__bj_image.png` (`player_total=10`, `is_soft=False`, `dealer_total=10`)
- `s18_10__soft.png` or `1-11_10__ace.png` (soft hands `is_soft=True`)
- `p12_3__pair.png` (`is_pair=True`)
- `sp12_3__aces.png` or `ps12_3__aces.png` (both `is_soft=True` and `is_pair=True`)

Run the test suite with:

```bash
pytest -v
```

## Error Capture

Whenever OCR or value parsing fails, `ErrorRecorder` writes a collision-free bundle to `errors/<category>/<YYYY-MM-DD>/<timestamp>_<stage>_<id>/` containing:
- `game_window.png` (original cropped game window image at the moment of error)
- `roi_crop.png` (cropped region of interest)
- `preprocessed.png` (thresholded/morphed image passed to OCR)
- `metadata.json` (ROI coordinates, raw OCR output, and error details)
