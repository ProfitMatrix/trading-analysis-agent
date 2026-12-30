# Reading the Playbook: Metrics → Execution

A practical guide to what every number in `backtest_playbook.json` (and the live
"ACTIVE GRID ARCHIVE SETUPS" block) means, and exactly how to act on it.

---

## Part 1 — The only unit that matters: R

**1R = your risk = the distance from entry to stop, in price.**
- Entry 50,274, stop 50,127 → 1R = 147 points. A +2R winner makes 2 × 147 = 294 points; a −1R loss loses exactly 147.
- Everything is measured in R so gold, BTC, and indices sit on one scale.
- Dollars depend on position size; **R is size-independent truth.** Learn to think in R, not dollars.

---

## Part 2 — Every metric, plain meaning, and the decision it drives

| Metric | What it means | What you DO with it |
|---|---|---|
| **expectancy_r** | Average R per trade over many trades. +0.26R = you net ~0.26× your risk per trade on average. | **THE edge number.** Positive after cost = playable. Your $ outcome ≈ expectancy_r × risk$ × number of trades. |
| **win_rate** | % of trades that profit. Here it's LOW (20–42%) — that's normal and fine. | Do **not** judge a setup by win rate. Judge by expectancy. Prepare mentally for losing streaks. |
| **win_rate_ci95** | 95% confidence range for the true win rate given the sample. | Wide band = uncertain. Trust narrow bands / big N. |
| **profit_factor** | Gross profit ÷ gross loss. 1.6 = $1.60 won per $1 lost. | Quick health check. >1 profitable, >1.5 solid. |
| **reach_1R / 2R / 3R** | How often price reached +1R/2R/3R before the stop. | Shows where realistic targets live. The 3R tail is where the money is made → it argues for letting winners run. |
| **expectancy_scaled_r** | Expectancy IF you bank thirds at 1R/2R. | Here it's usually **lower** than expectancy_r → **don't scale out; run the full position to the zone target.** |
| **confidence** | Sample-size trust: low <20, medium 20–49, high 50+. | Never size up on `low`. |
| **oos_survivor** | Did the edge hold on unseen (out-of-sample) data? | **THE trust gate.** Only size up on `OOS:SURVIVED`. `OOS:FAILED` = curve-fit, ignore it even if it looks clean. |
| **median_mae_r** | Median heat against you before the trade worked (negative). | Near −1R means stops get tested often (normal for tight structural stops). |
| **median_mfe_r** | Median best-case profit reached before exit. | High MFE vs your exit = profit left on the table → informs target placement. |
| **hurst_regime / vol_regime / session** | Context tags (trending/mean-revert; low/normal/high vol; NY/Asia…). | Use as filters — prefer a survivor **in its winning regime**. |

---

## Part 3 — Win rate vs expectancy (the mental model)

This method is **low-win-rate, fat-winner.** You will lose 6–7 of every 10 trades and still
profit, because winners run 2–4R while losers cost 1R.

- **Losing streaks are normal.** At a 30% win rate, runs of 6–8 losses happen routinely.
- Your job is to (a) take *every* qualified survivor setup and (b) let winners run to the zone
  target. Skip trades or cut winners early and the expectancy never shows up.

---

## Part 4 — Leverage: the part that blows accounts

**The mindset that saves you: leverage is NOT risk. Position size × stop distance = risk.**

Your real risk per trade is `position_size × stop_distance`. You control it with **size**, set by
the 1–2% rule. Leverage (notional ÷ equity) is just the mechanism that lets you *hold* the
position — it's a **consequence of your stop, not a dial you crank.**

### The only sizing formula you need
1. **Risk $** = Account × Risk%   (use **1%** until an edge is proven live; never exceed 2%).
2. **Stop distance** = |entry − stop|  (in the instrument's units).
3. **Value per unit move** for your instrument & lot size (from your broker's contract specs).
4. **Position size** = Risk $ ÷ (Stop distance × value-per-unit).
5. **Notional** = Position size × price.  **Effective leverage** = Notional ÷ Account  (just reporting).

### Worked example — EURUSD, $2,000 account, 1% risk
- Risk $ = $2,000 × 1% = **$20**.
- Entry 1.0850, stop 1.0820 → stop distance = **30 pips**.
- Pip value: 1.00 lot = $10/pip, 0.10 lot = $1/pip, 0.01 lot = $0.10/pip.
- **Position size = $20 ÷ (30 × $10) = 0.067 lots** (≈ 0.07).
- Notional ≈ 0.067 × 100,000 × 1.085 ≈ **$7,270 → effective leverage ≈ 3.6×.**
- You did **not** choose 3.6×; the stop chose it. If instead you "maxed" 1:500 (~9.2 lots), that
  same 30-pip stop = **$2,760 loss = 138% of the account = blown.** Same setup, ruin vs. 1% —
  the only difference is size discipline.

### About the IP's "33 pips = 100% / full-margin / barcode"
That is ~100% risk per trade. It is not a strategy — it's a coin flip on your whole account, and at
a 30% win rate it trends to zero. The real, validated edges here are **+0.1 to +0.5R** — you
harvest them with **survivable size over many trades**, never one hero bet.

### How many straight losses each risk level survives
| Risk per trade | 10 losses in a row | Verdict |
|---|---|---|
| 1% | ~9.6% drawdown | Normal, survivable |
| 2% | ~18% | Aggressive but OK |
| 5% | ~40% | Dangerous |
| 10%+ | ~65%+ | Ruin |

---

## Part 5 — From metrics to a trade (the checklist)
1. **OOS:SURVIVED?** No → paper-trade only.
2. **N ≥ 20** (medium/high confidence)? No → paper.
3. **expectancy_r > 0** after costs?
4. In its **winning regime/session**?
5. **Size = 1%** of account (up to 2% only if survivor + high confidence).
6. **Enter on the trigger candle close**, stop at structure, **run to the zone-to-zone target**.
7. **Accept the loss rate; let the fat tail pay.**

> Bottom line: trust `oos_survivor` + `expectancy_r` + `confidence`. Size with the 1% formula.
> Ignore the temptation of leverage. Let winners run. That's the whole game.
