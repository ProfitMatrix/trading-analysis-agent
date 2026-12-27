"""
Deterministic per-symbol signal score (Phase 4).

Combines things the pipeline already computes — timeframe indicator alignment,
backtested edge (win rate / expectancy / out-of-sample survival) from
live_setups.py, and exhaustion warnings — into one 0-100 score and a plain
suggestion label. No AI call: identical inputs always produce the identical
score, so it's safe to trust run-to-run and cheap to recompute anywhere
(report, dashboard, CLI).
"""

# (score floor, bullish label, bearish label) — checked top-down, first match wins.
_LEVELS = [
    (80, "Strong Buy", "Strong Sell"),
    (65, "Buy", "Sell"),
    (35, "Neutral / Wait", "Neutral / Wait"),
    (20, "Reduce / Avoid", "Reduce / Avoid"),
]


def tf_alignment(tfs: dict) -> tuple[int, int, str]:
    """Count bullish/bearish signals across timeframes. Returns (bull, bear, label)."""
    bull = bear = 0
    for tf, d in tfs.items():
        score = 0
        if d.get("macd_signal") == "Bullish": score += 1
        if d.get("macd_signal") == "Bearish": score -= 1
        ema = d.get("ema_trend", "")
        if "Uptrend" in ema or "Above" in ema: score += 1
        if "Downtrend" in ema or "Below" in ema: score -= 1
        rsi = d.get("rsi", 50) or 50
        if rsi > 55: score += 0.5
        if rsi < 45: score -= 0.5
        if score > 0: bull += 1
        elif score < 0: bear += 1

    total = bull + bear
    if total == 0:
        return 0, 0, "Neutral"
    pct_bull = bull / total * 100
    if pct_bull >= 70: label = "Aligned Bullish"
    elif pct_bull <= 30: label = "Aligned Bearish"
    elif pct_bull > 50: label = "Leaning Bullish"
    elif pct_bull < 50: label = "Leaning Bearish"
    else: label = "Mixed"
    return bull, bear, label


def _best_setup_for(symbol: str, live_setups: list) -> dict | None:
    cands = [s for s in live_setups if s.get("pair") == symbol]
    if not cands:
        return None
    def rank(s):
        st = s.get("stats") or {}
        return (0 if st.get("oos_survivor") else 1, -(st.get("expectancy_r") or -999))
    return sorted(cands, key=rank)[0]


def _label_for(score: int, direction: str) -> str:
    if direction not in ("long", "short"):
        return "Neutral / Wait"
    bullish = direction == "long"
    # Shorts score BELOW 50, so measure conviction as distance in the trade's own
    # direction — otherwise a fully bearish pair never clears a "Sell" floor.
    conviction = score if bullish else 100 - score
    for floor, bull_lbl, bear_lbl in _LEVELS:
        if conviction >= floor:
            return bull_lbl if bullish else bear_lbl
    return "Reduce / Avoid"


def _best_zone_for(symbol: str, watch_zones: list) -> dict | None:
    cands = [z for z in watch_zones if z.get("pair") == symbol]
    if not cands:
        return None
    return sorted(cands, key=lambda z: (0 if z["status"] == "ARMED" else 1, -z["confluence"]))[0]


def score_symbol(symbol: str, tech_summary: dict, live_setups: list = None,
                  exhaustion_data: dict = None, watch_zones: list = None,
                  trend: dict = None, cross: dict = None) -> dict:
    """Deterministic 0-100 score + suggestion label for one symbol.

    Returns {symbol, score, direction ('long'/'short'/'neutral'), label, reasons: [str,...]}.
    """
    live_setups = live_setups or []
    tfs = tech_summary.get("timeframes", {})
    reasons = []

    bull, bear, align_label = tf_alignment(tfs)
    total_tf = bull + bear
    score = 50.0
    direction = "neutral"

    if total_tf:
        pct_bull = bull / total_tf
        score += (pct_bull - 0.5) * 40  # +/-20
        direction = "long" if pct_bull > 0.5 else "short" if pct_bull < 0.5 else "neutral"
        reasons.append(f"TF alignment: {bull} bull / {bear} bear across {total_tf} TFs ({align_label})")

    if trend and trend.get("available"):
        # Higher-timeframe trend is the strongest directional evidence we have, so it
        # moves the score further (+/-30) than the raw indicator count (+/-20).
        score += trend["score"] * 0.30
        if abs(trend["score"]) >= 25:  # a clear trend decides direction over the TF indicator vote
            direction = "long" if trend["score"] > 0 else "short"
        reasons.insert(0, f"Trend: {trend['label']} ({trend['score']:+d}) — " + trend["reasons"][0]
                       if trend["reasons"] else f"Trend: {trend['label']} ({trend['score']:+d})")

    setup = _best_setup_for(symbol, live_setups)
    if setup:
        st = setup.get("stats") or {}
        conf = setup.get("confluence", 0) or 0
        setup_dir = "long" if setup.get("dir") == "long" else "short"

        if st.get("oos_survivor"):
            exp_r = st.get("expectancy_r", 0) or 0
            edge_component = min(20, max(0, exp_r * 15 + 5))
            reasons.append(f"Backtested edge SURVIVED out-of-sample: {setup['setup']} "
                            f"exp={exp_r:+.2f}R win={st.get('win_rate', 0) * 100:.0f}%")
        elif st.get("oos_tested"):
            edge_component = -10
            reasons.append(f"Backtested edge FAILED out-of-sample (curve-fit risk): {setup['setup']}")
        elif st:
            edge_component = 3
            reasons.append(f"Setup detected ({setup['setup']}) — too few trades to validate yet")
        else:
            edge_component = 2
            reasons.append(f"Setup detected ({setup['setup']}) — no historical sample")

        conf_component = (conf - 50) / 50 * 10  # +/-10 around neutral 50 confluence
        signed = edge_component + conf_component
        score += signed if setup_dir == "long" else -signed
        if direction == "neutral":
            direction = setup_dir
        reasons.append(f"Confluence: {conf}/100")
    else:
        zone = _best_zone_for(symbol, watch_zones or [])
        if zone:
            reasons.append(
                f"{zone['status']} zone at {zone['level']:.6g} ({zone['dir'].upper()}, "
                f"confluence {zone['confluence']}/100) — no live setup yet, this is what to watch"
            )

    ed = (exhaustion_data or {}).get(symbol)
    if ed and ed.get("confluence_signal") in ("BOTTOM_EXHAUSTION", "TOP_EXHAUSTION"):
        confirmed = bool(ed.get("higher_tf_confirms"))
        caution_dir = "long" if ed["confluence_signal"] == "BOTTOM_EXHAUSTION" else "short"
        reasons.append(
            f"{'STRONG' if confirmed else 'Weak'} {ed['confluence_signal']} detected — "
            f"{'reversal watch' if confirmed else 'early warning only, not standalone'}"
        )
        # A confirmed exhaustion against the current direction pulls the score toward neutral.
        if confirmed and direction != "neutral" and caution_dir != direction:
            score -= 8 if direction == "long" else -8  # pull toward neutral 50

    # Context feeds (cross_check.py): independent feeds agreeing is mild confirmation;
    # one reading the opposite trend pulls the score toward neutral. Never a veto.
    consensus = (cross or {}).get("consensus")
    if direction != "neutral" and consensus in ("confirmed", "conflict"):
        toward = 1 if direction == "long" else -1
        if consensus == "confirmed":
            score += 4 * toward
            reasons.append("Context feeds (spot / futures) confirm the trend")
        else:
            score -= 8 * toward
            reasons.append("Context feeds CONFLICT: a spot or futures feed reads the opposite trend")

    score = int(round(max(0, min(100, score))))
    return {
        "symbol": symbol, "score": score, "direction": direction,
        "label": _label_for(score, direction), "reasons": reasons,
    }


def score_all(tech_summaries: list, live_setups: list = None, exhaustion_data: dict = None,
              watch_zones: list = None, trends: dict = None, cross_checks: dict = None) -> dict:
    """{symbol: score_symbol(...)} for every pair in tech_summaries."""
    trends = trends or {}
    cross_checks = cross_checks or {}
    return {
        ts["symbol"]: score_symbol(ts["symbol"], ts, live_setups, exhaustion_data, watch_zones,
                                   trends.get(ts["symbol"]), cross_checks.get(ts["symbol"]))
        for ts in tech_summaries
    }
