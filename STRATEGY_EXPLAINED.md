# GOP3 Poker Strategy Engine — Deep Dive

> **Source file:** `gop3/games/poker/strategy.py`  
> **Related:** `gop3/games/poker/simulation.py` (Monte Carlo equity), `gop3/games/poker/runner.py` (live loop), `gop3/config.py` (ROI / window layout)

---

## 1. Project Overview & Where strategy.py Fits

GOP3 is a computer-vision + AI bot for **Governor of Poker 3** (5‑player Texas Hold'em).  
The pipeline for each decision is:

```
Screenshot → Table Extractor (cards, pot, call, stack, opponents)
      ↓
   strategy.py  ← you are here
      ↓
   Action: Fold / Check / Call / Raise (with size)
```

`strategy.py` is the **EV (Expected Value) decision engine**. It does not look at pixels.  
It receives:

| Input | Meaning |
|-------|---------|
| `hand` | Hero's 2 hole cards (e.g. `["Ah", "Kh"]`) |
| `board` | Community cards (0–5) |
| `opponents` | Number of active opponents (1–4) |
| `pot_value` | Chips already in the pot |
| `call_value` | Chips needed to call (0 = check option) |
| `min_raise` / `max_raise` | Legal raise bounds |
| `hero_stack` / `opp_stack` | Effective stack sizes |
| `get_equity` | Optional equity callback (defaults to Monte Carlo) |
| `continue_prob_fn` | Model of how likely an opponent is to call a raise |
| `rake_percent` / `rake_cap` | Rake configuration |

It returns a dict with `best_action`, `amount`, `ev`, `ev_call`, and `details`.

---

## 2. The Mathematical Building Blocks

### 2.1 Expected Value (EV) of a Call

```python
def compute_ev(pot_value, call_value, win_prob, lose_prob):
    pot_if_call = pot_value + call_value
    return (win_prob * pot_if_call) - (lose_prob * call_value)
```

**Formula:**

```
EV(call)  =  P(win) × (pot + call)  −  P(lose) × call
```

If there is a tie probability `P(tie)`, the pot is split:

```
EV(call)  =  P(win) × (pot + call)
          + P(tie) × 0.5 × (pot + call)
          − P(lose) × call
```

**Intuition:** You risk `call` to win `pot + call`. If your equity exceeds the pot odds (`call / (pot + call)`), the call is +EV.

---

### 2.2 Sigmoid — Squashing Any Number into [0, 1]

```python
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))
```

```
        1.0 ┤
            │
        0.5 ┼───────── x = 0
            │
        0.0 ┼─────────────────────
            -10   -5    0    5   10
```

Used to convert a **raise size** into a **continue probability**. Larger raises → lower probability opponents continue.

---

### 2.3 Logistic Continue Probability

```python
def logistic_continue_prob(R):
    a, b = -0.2, -0.0002
    return sigmoid(a + b * R)
```

**Formula:**

```
p_cont(R) = 1 / (1 + exp(−(−0.2 − 0.0002 × R)))
```

| Raise `R` | `a + b·R` | `p_cont` (≈) |
|-----------|-----------|-------------|
| 0         | −0.20     | 0.450       |
| 500       | −0.30     | 0.426       |
| 1 000     | −0.40     | 0.401       |
| 2 000     | −0.60     | 0.354       |
| 5 000     | −1.20     | 0.231       |
| 10 000    | −2.20     | 0.100       |

This is a **population model**: “if I raise `R`, what fraction of opponents will call?”  
The constants `a = -0.2` and `b = -0.0002` are **hand-tuned heuristics**, not derived from opponent data.

---

### 2.4 Conservative Continue Probability (Multiway Floor)

```python
def conservative_continue_prob(R, opponents):
    a, b = -0.2, -0.0002
    base = sigmoid(a + b * R)
    p_floor = min(0.18 + 0.03 * max(0, opponents - 1), 0.32)
    return max(base, p_floor)
```

**Formula:**

```
p_cont(R, n) = max( sigmoid(−0.2 − 0.0002·R),
                    min(0.18 + 0.03·max(0, n−1), 0.32) )
```

| Opponents | Floor |
|-----------|-------|
| 1         | 0.18  |
| 2         | 0.21  |
| 3         | 0.24  |
| 4         | 0.27  |
| 5+        | 0.30  |

**Why?** In multiway pots, someone almost always calls. The floor prevents the model from believing everyone folds to a large raise when there are 3+ opponents — a common over‑aggression bug.

---

### 2.5 Binomial PMF — “How Many Opponents Call?”

```python
def binom_pmf(n, k, p):
    return comb(n, k) * (p ** k) * ((1 - p) ** (n - k))
```

**Formula:**

```
P(X = k) = C(n, k) · p^k · (1−p)^(n−k)
```

Where:
- `n` = number of opponents
- `k` = number who continue (call your raise)
- `p` = per‑opponent continue probability

This turns the **per‑opponent** model into a **distribution over how many callers** you face.

Example: `n=3`, `p=0.30`

```
P(k=0) = C(3,0)·0.3⁰·0.7³  = 0.343  (34.3% — everyone folds)
P(k=1) = C(3,1)·0.3¹·0.7²  = 0.441  (44.1% — one caller)
P(k=2) = C(3,2)·0.3²·0.7¹  = 0.189  (18.9% — two callers)
P(k=3) = C(3,3)·0.3³·0.7⁰  = 0.027  ( 2.7% — three callers)
```

---

### 2.6 Equity via Monte Carlo

The default equity engine (in `simulation.py`) deals random cards to opponents and the remaining board, then evaluates with `phevaluator`:

```
win, lose, tie = monte_carlo(hand, board, opponents=k, samples=20000)
```

Result: `[win_pct, lose_pct, tie_pct]` — e.g. `[0.62, 0.35, 0.03]`.

These are **sampled estimates**, not exact combinatorics. With 20,000 samples the standard error is roughly:

```
SE ≈ sqrt(p·(1−p) / 20000)  ≈  0.0035  (for p ≈ 0.5)
```

Equity is **cached per opponent count** via `functools.lru_cache`, so raising against 1, 2, or 3 callers does not re‑simulate.

---

### 2.7 Rake

```python
def apply_rake(pot_total):
    rake = pot_total * rake_percent
    if rake_cap is not None:
        rake = min(rake, rake_cap)
    return rake
```

Rake is subtracted from the pot before awarding winnings:

```
net_pot = pot_total − rake
```

Default `rake_percent = 0.0` (rake disabled in the current codebase).

---

## 3. The Main Engine: `decide_action_pro`

This is the orchestrating function. Here is the **decision pipeline** as a flow diagram:

```mermaid
flowchart TD
    A[Start: decide_action_pro] --> B[Normalize inputs<br/>stacks, raise bounds]
    B --> C{call_value == 0?}
    C -- Yes --> D[Cap max_raise by pot & 4×min_raise]
    C -- No --> E[Use max_raise as-is]
    D --> F[Build equity callback<br/>Monte Carlo or user-supplied]
    E --> F
    F --> G[Compute EV(call/check)]
    G --> H{opponents ≥ 3 AND<br/>no bet facing us?}
    H -- Yes --> I[Equity gate:<br/>win ≥ 1/(opp+1.5)?]
    H -- No --> J[Allow raises]
    I -- Fail --> K[Block raises]
    I -- Pass --> J
    J --> L[Sweep raise sizes:<br/>min_raise → max_raise step min_raise]
    L --> M[For each size R:<br/>compute multiway EV]
    M --> N[Track best EV & action]
    N --> O{call_value > 0 AND<br/>best EV ≤ 0?}
    O -- Yes --> P[Return FOLD]
    O -- No --> Q[Return best action<br/>(check/call/raise)]
```

### 3.1 Step-by-Step Walkthrough

#### Step 1 — Input Normalization

```python
opponents = max(0, int(opponents))
hero_stack_val = inf if None else max(0, hero_stack)
opp_stack_val  = inf if None else max(0, opp_stack)

max_affordable_raise = hero_stack_val − call_value
max_raise = min(max_raise, max_affordable_raise)
min_raise = max(0, min_raise)

if call_value == 0:
    max_raise = min(max_raise, pot_value, 4.0 * max(1.0, min_raise))
```

**What happens:**
- Stacks default to infinite if not provided.
- You cannot raise more than `hero_stack − call_value`.
- If `call_value == 0`, the raise is capped at `pot_value` and `4 × min_raise`.

#### Step 2 — Equity Callback

```python
if get_equity is None:
    @lru_cache(None)
    def _equity(k):
        win, lose, tie = sim.monte_carlo(hand, board, opponents=k, samples=equity_samples)
        return (win, tie)
    get_equity = _equity
else:
    get_equity = lru_cache(None)(get_equity)
```

- `get_equity(k)` returns `(win_prob, tie_prob)` against `k` opponents.
- `lose_prob` is derived as `1 − win − tie`.
- Results are memoized — simulating against 1 caller, then 2 callers, does not repeat work.

#### Step 3 — Call / Check EV

```python
def ev_call_option():
    k = max(1, opponents)   # at least 1 opponent for equity
    win, tie = get_equity(k)
    lose = max(0, 1 − win − tie)
    
    if call_value == 0:
        pot_sd = pot_value
        return win × (pot_sd − rake) + tie × 0.5 × (pot_sd − rake)
    else:
        pot_sd = pot_value + call_value
        return win × (pot_sd − rake) + tie × 0.5 × (pot_sd − rake) − lose × call_value
```

**Formula (facing a bet):**

```
EV(call) = P(win)·(pot + call − rake)
         + P(tie)·0.5·(pot + call − rake)
         − P(lose)·call
```

**Formula (checking, no bet):**


#### Step 4 — Raise EV

```python
def ev_raise_option(R, p_cont_override=None):
    p_cont = clamp(continue_prob_fn(R), 0, 1)
    
    ev = 0
    for k in 0 .. opponents:
        pk = binom_pmf(opponents, k, p_cont)
        
        if k == 0:
            ev += pk × pot_value          # everyone folds, you win the pot
            continue
        
        hero_invest = call_value + R
        caller_each = R                   # each caller matches your raise
        pot_sd = pot_value + hero_invest + k × caller_each
        
        win, tie = get_equity(k)
        lose = 1 − win − tie
        
        ev_k = win × (pot_sd − rake) + tie × 0.5 × (pot_sd − rake) − lose × hero_invest
        ev += pk × ev_k
    
    return ev
```

**What this does:**

1. For each possible number of callers `k` (from 0 to all opponents), compute the probability `pk` using the binomial distribution.
2. If `k = 0` (everyone folds): you win the current pot uncontested.
3. If `k ≥ 1`: you put in `call_value + R`, each caller puts in `R`, the pot grows, and you realize your equity against `k` opponents.
4. The final EV is the **probability‑weighted average** across all `k`.

**Expanded formula:**

```
EV(raise R) = Σₖ₌₀ⁿ [ C(n,k)·pᵏ·(1−p)ⁿ⁻ᵏ × EVₖ ]

EVₖ (k = 0) = pot
EVₖ (k ≥ 1) = P(winₖ)·(pot + call + R + k·R − rake)
            + P(tieₖ)·0.5·(pot + call + R + k·R − rake)
            − P(loseₖ)·(call + R)
```

#### Step 5 — Raise Sizing Sweep

```python
if allow_raises and min_raise > 0 and max_raise >= min_raise:
    R = min_raise
    seen = set()
    while R <= max_raise + 1e-9:
        Rr = round(R)
        if Rr not in seen:
            p_cont = conservative_continue_prob(Rr, opponents)
            evR = ev_raise_option(Rr, p_cont_override=p_cont)
            out_details[f"raise_{Rr}"] = evR
            if evR > best_ev:
                best_action, best_amount, best_ev = ("raise", Rr, evR)
            seen.add(Rr)
        R += min_raise
```

- It tests every raise size from `min_raise` to `max_raise` in steps of `min_raise`.
- For each size, it uses `conservative_continue_prob` (which applies the multiway floor).
- It records every `raise_X` EV in `out_details` for debugging.

#### Step 6 — Equity Gate

```python
if call_value == 0 and opponents >= 3:
    equity_gate = 1.0 / (opponents + 1.5)
    win_gate, _ = get_equity(max(1, opponents))
    if win_gate < equity_gate:
        allow_raises = False
```

**Formula:**

```
gate = 1 / (opponents + 1.5)
```

| Opponents | Gate (minimum win%) |
|-----------|-------------------|
| 3         | 28.6% |
| 4         | 25.0% |

If your raw equity against all opponents is below this gate, raising is **disallowed entirely** when no one has bet you. This prevents bluffing into multiway pots with junk.

#### Step 7 — Fold Threshold

```python
if call_value > 0 and best_ev <= 0.0:
    return {"best_action": "fold", ...}
```

If you are facing a bet and the best option (call or raise) has EV ≤ 0, you **fold**.  
When `call_value == 0`, checking (EV ≥ 0 usually) is always available, so folding is never chosen.

```
EV(check) = P(win)·(pot − rake)
          + P(tie)·0.5·(pot − rake)
```

---

## 4. Visual Examples & Walkthrough

### Example Scenario

**Hero:** `A♠ K♠`  
**Board:** `Q♥ J♥ T♦` (open‑ended straight draw + flush draw)  
**Pot:** 40,000  
**Call:** 10,000  
**Opponents:** 2  
**Hero stack:** 100,000  
**Min raise:** 5,000 | **Max raise:** 20,000  
**Equity samples:** 20,000  

---

### 4.1 Equity Estimates

| Opponents `k` | Win | Tie | Lose |
|--------------|-----|-----|------|
| 1 | 0.61 | 0.02 | 0.37 |
| 2 | 0.44 | 0.03 | 0.53 |

---

### 4.2 EV of Calling

```
pot_sd = 40,000 + 10,000 = 50,000
rake = 0

EV(call) = 0.44 × 50,000 + 0.03 × 0.5 × 50,000 − 0.53 × 10,000
         = 22,000 + 750 − 5,300
         = 17,450
```

**Call is +17,450 chips EV.**

---

### 4.3 EV of Raising (Example: R = 10,000)

`conservative_continue_prob(10000, 2)`:
- base = sigmoid(−0.2 − 0.0002×10000) = sigmoid(−2.2) ≈ 0.100
- floor = min(0.18 + 0.03×1, 0.32) = 0.21
- p_cont = max(0.100, 0.21) = **0.21**

Binomial distribution for n=2, p=0.21:

```
P(k=0) = 0.79²   = 0.6241   (62.4% — both fold)
P(k=1) = 2×0.21×0.79 = 0.3318 (33.2% — one caller)
P(k=2) = 0.21²   = 0.0441   ( 4.4% — both call)
```

**k=0 (everyone folds):**
```
EV₀ = pot = 40,000
```

**k=1 (one caller):**
```
hero_invest = 10,000 + 10,000 = 20,000
pot_sd = 40,000 + 20,000 + 1×10,000 = 70,000
EV₁ = 0.61 × 70,000 + 0.02 × 0.5 × 70,000 − 0.37 × 20,000
    = 42,700 + 700 − 7,400
    = 36,000
```
*(using k=1 equity: win=0.61, tie=0.02)*

**k=2 (two callers):**
```
hero_invest = 20,000
pot_sd = 40,000 + 20,000 + 2×10,000 = 80,000
EV₂ = 0.44 × 80,000 + 0.03 × 0.5 × 80,000 − 0.53 × 20,000
    = 35,200 + 1,200 − 10,600
    = 25,800
```

**Total EV(raise 10,000):**
```
= 0.6241 × 40,000  + 0.3318 × 36,000 + 0.0441 × 25,800
= 24,964 + 11,945 + 1,138
= 38,047
```

**Raise EV = 38,047 vs Call EV = 17,450 → RAISE is better.**

---

### 4.4 EV Curve Across Raise Sizes

Here is what the engine evaluates (illustrative numbers):

```text
Raise Size (R)   p_cont   EV(raise)     Action
─────────────────────────────────────────────
5,000            0.24     +28,400       ✗ (less than call)
10,000           0.21     +38,047       ✓ BEST
15,000           0.21     +34,200       ✗
20,000           0.21     +29,500       ✗

Call EV: +17,450
```

```mermaid
xychart-beta
    title "EV vs Raise Size (example)"
    x-axis [5000, 10000, 15000, 20000]
    y-axis "EV (chips)" 15000 --> 40000
    line [28400, 38047, 34200, 29500]
    line [17450, 17450, 17450, 17450]
```

> The engine picks the peak of the raise curve. In this example, raising 10,000 is the sweet spot — large enough to build the pot when called, small enough that opponents still continue often enough.

---

### 4.5 Sigmoid Continue Probability Curve

```text
p_cont
1.0 ┤
    │
0.5 ┼─────● (R=0, p≈0.45)
    │     \
0.2 ┼      \● (R=5000, p≈0.23)
    │       \
0.0 ┼────────\──────────────► Raise R
    0     2500   5000   7500  10000
```

---

### 4.6 Decision Tree for the Example

```mermaid
flowchart TD
    A[decide_action_pro] --> B[EV(call) = +17,450]
    B --> C[Equity gate: opponents=2 < 3, skip gate]
    C --> D[Sweep raises 5k→20k step 5k]
    D --> E[raise 5000: EV +28,400]
    D --> F[raise 10000: EV +38,047 ← BEST]
    D --> G[raise 15000: EV +34,200]
    D --> H[raise 20000: EV +29,500]
    F --> I[best_ev 38,047 > ev_call 17,450]
    I --> J[Return: RAISE 10,000]
```


---

## 5. How to Improve for Profitability (Tuning Guide)

The current engine is a **skeleton** — mathematically sound but uses hard‑coded population heuristics. To make it profitable in real GOP3 games, you need to tune it to actual opponent behavior and table dynamics.

### 5.1 Parameter Reference

| Parameter | Default | Role | Effect of increasing |
|-----------|---------|------|---------------------|
| `a` (logistic intercept) | −0.2 | Baseline continue probability at R=0 | Higher → opponents called more often → raising becomes more attractive |
| `b` (logistic slope) | −0.0002 | How fast continue probability drops with raise size | More negative → bigger raises fold everyone → smaller optimal raise sizes |
| Multiway floor base | 0.18 | Minimum p_cont vs 1 opponent | Higher → model assumes sticky opponents → favors larger raises for value |
| Multiway floor increment | 0.03 | Added floor per extra opponent | Higher → more respect for multiway pots → fewer bluff raises |
| Multiway floor cap | 0.32 | Absolute maximum floor | Higher → never assume everyone folds vs 4+ opponents |
| Equity gate denominator | 1.5 | `1 / (opponents + 1.5)` | Larger denominator → lower gate → easier to raise multiway |
| `equity_samples` | 20,000 | Monte Carlo iterations | Higher → more accurate equity, slower decisions |
| `rake_percent` | 0.0 | Rake taken from pot | Higher → reduces EV of all actions, favors folding |


### 5.2 Tuning `continue_prob_fn` — Tight vs Aggressive Model

The function you pass as `continue_prob_fn` is the single biggest lever.

#### Option A: Tight / Exploitative (assume opponents fold a lot)

```python
def tight_continue_prob(R):
    a, b = -0.5, -0.0005   # steeper drop, lower baseline
    return sigmoid(a + b * R)
```
- **Use when:** Opponents are nits, you have fold equity, you want to bluff more.
- **Result:** Smaller optimal raises, more bluff raises, higher variance.

#### Option B: Loose / Calling Station (assume opponents call a lot)

```python
def loose_continue_prob(R):
    a, b = 0.0, -0.0001    # high baseline, slow drop
    p = sigmoid(a + b * R)
    return max(p, 0.35)    # floor: at least 35% call
```
- **Use when:** Opponents call too much, you have value hands.
- **Result:** Larger value raises, fewer bluffs, lower variance.

#### Option C: Dynamic / Table‑Aware (recommended)

```python
def adaptive_continue_prob(R, opponents_history=None):
    # Base logistic
    p = logistic_continue_prob(R)
    
    # Adjust based on observed opponent tendencies
    if opponents_history:
        avg_vpip = opponents_history.avg_vpip  # voluntarily put money in pot
        p = p * (0.5 + avg_vpip)   # loose opponents call more
    
    return clamp(p, 0.05, 0.95)
```


### 5.3 Risk More vs Risk Less

| Goal | Adjustment |
|------|------------|
| **Risk more** (aggressive, higher variance) | - Lower `a` (e.g. −0.4) → lower fold equity assumption<br>- Lower equity gate denominator (e.g. 1.2) → raise more multiway<br>- Increase `max_raise`<br>- Reduce `equity_samples` (faster, noisier decisions) |
| **Risk less** (tight, lower variance) | - Raise multiway floor (e.g. 0.25 → 0.40)<br>- Increase equity gate denominator (e.g. 2.0) → need stronger hands to raise<br>- Decrease `max_raise`<br>- Increase `rake_percent` if applicable |

### 5.4 Making It Profitable In‑Game — Concrete Steps

1. **Replace the heuristic continue function with data.**
   Track every showdown: what raise size did you make, how many opponents called? Fit a logistic regression:
   ```
   logit(p_called) = α + β × raise_size
   ```
   Use the fitted α, β as your `a, b`.

2. **Use exact equity preflop, Monte Carlo postflop.**
   Preflop equity vs random hands can be computed exactly (169 starting hand categories). Use a lookup table instead of Monte Carlo for speed and precision.

3. **Add position awareness.**
   Current code treats all opponents equally. In reality, opponents behind you are more likely to call/raise than those already acting. Weight `p_cont` by position.

4. **Add stack‑size awareness (SPR).**
   When effective stacks are small relative to the pot (low SPR), raising is less attractive because you can’t maneuver postflop. Cap max raise as a function of SPR:
   ```
   max_raise = min(max_raise, pot_value × SPR_multiplier)
   ```

5. **Add bet sizing based on board texture.**
   Dry boards (rainbow, no draws): smaller continuation bets.  
   Wet boards (draws): larger raises to charge draws.  
   You can modulate `p_cont` slope `b` based on board coordination.

6. **Track opponent-specific models.**
   Maintain a dict `{opponent_name: continue_prob_fn}` and use the appropriate one based on who is still in the hand.

7. **Add bankroll management.**
   Never risk more than X% of `hero_stack` on a single decision. Add a max risk parameter:
   ```
   max_risk = hero_stack * 0.05
   max_raise = min(max_raise, call_value + max_risk)
   ```

8. **Increase `equity_samples` in late streets.**
   Preflop/flop: 10,000 samples is fine. Turn/river: use 100,000+ because equity changes dramatically and decisions are larger.

9. **Handle rake properly.**
   If GOP3 takes rake, set `rake_percent` and `rake_cap` accurately. Rake makes marginal calls negative and favors folding.

10. **Log decisions for post‑session review.**
    Save every `decide_action_pro` result (hand, board, pot, call, chosen action, EV of all options) to a JSONL file. Review losing sessions to find leaks in the model.


## 6. Limitations of the Current Implementation

| Issue | Impact | Fix |
|-------|--------|-----|
| `continue_prob_fn` is a static heuristic | Doesn't adapt to opponent tendencies | Fit from hand history |
| No position weighting | Treats early/late position equally | Add position-aware p_cont |
| No stack-to-pot ratio logic | May over-raise short-stacked | SPR-based raise caps |
| No bet-sizing by board texture | Same raise size on dry/wet boards | Texture-dependent sizing |
| `rake_percent = 0` by default | Ignores rake if present | Configure rake correctly |
| `equity_samples = 20000` | ~0.35% standard error | Increase for river decisions |
| No bluff detection / opponent modeling | Cannot exploit specific leaks | Per-opponent models |
| No bankroll management | Can suggest over-aggressive plays | Add max-risk parameter |

---

## 7. Quick Reference: Reading the Output Dict

```python
result = decide_action_pro(...)

result["best_action"]   # "fold" | "check" | "call" | "raise"
result["amount"]        # chips to put in (0 for fold/check)
result["ev"]            # expected value of the best action
result["ev_call"]       # expected value of calling/checking
result["details"]       # {
                          #   "call": 17450.0,
                          #   "raise_5000": 28400.0,
                          #   "raise_10000": 38047.0,
                          #   ...
                          # }
```

If `best_action == "fold"`, `ev_call` will still show the (negative) EV of calling, telling you how close the decision was.

---

## 8. Summary

`strategy.py` is a **multiway EV maximizer** that:

1. Estimates hand equity vs `k` opponents via Monte Carlo.
2. Computes EV of calling/checking directly.
3. Computes EV of raising by weighting over **how many opponents call**, using a binomial distribution with a logistic continue‑probability model.
4. Sweeps raise sizes to find the maximum EV raise.
5. Folds if facing a bet and all options are −EV.

It is **correct in principle** but **naive in practice** because the opponent model (`logistic_continue_prob`) is hard‑coded. The path to profitability is replacing that heuristic with opponent‑specific, data‑driven continue probabilities, adding position/stack awareness, and logging decisions for continuous improvement.


