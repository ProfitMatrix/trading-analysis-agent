"""
Report generator — The Grid Archive Pro Tier

Layout:
  1. Header + market status
  2. Trade Briefing — one card per pair: what aligns, the plan, why
  3. Market Data Cards — Hurst/GARCH, economic events, sector heat
  4. Raw Data — full indicator tables + linked news articles (collapsible)
"""

import os
import re
import base64
import html as html_lib
from datetime import datetime
from config import REPORTS_DIR, BASE_DIR
from signal_score import tf_alignment as _tf_alignment

# ── Branding (GeeTheProfit) ────────────────────────────────────────────────────
BRAND_NAME    = "GEE THE PROFIT"
BRAND_TAGLINE = "Grid Archive · Pro-Tier Trade Signals"
BRAND_URL     = "https://geetheprofit.com"
_LOGO_PATH    = os.path.join(BASE_DIR, "assets", "gee-logo.jpg")


def _logo_data_uri() -> str:
    """Base64-embed the GeeTheProfit logo so the report stays one portable HTML
    file (same technique used for chart images) — empty string if missing."""
    try:
        with open(_LOGO_PATH, "rb") as f:
            b64 = base64.standard_b64encode(f.read()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except OSError:
        return ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _esc(s):
    return html_lib.escape(str(s)) if s else ""


def _md_to_html(text: str) -> str:
    """Minimal markdown → HTML for the AI analysis block."""
    text = html_lib.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*",     r"<em>\1</em>",         text)
    text = re.sub(r"^### (.+)$",    r"<h4>\1</h4>",         text, flags=re.MULTILINE)
    text = re.sub(r"^## (.+)$",     r"<h3>\1</h3>",         text, flags=re.MULTILINE)
    text = re.sub(r"^# (.+)$",      r"<h2>\1</h2>",         text, flags=re.MULTILINE)
    text = re.sub(r"^---+$",        r"<hr>",                 text, flags=re.MULTILINE)
    text = text.replace("\n", "<br>")
    return text


# Display precision per asset class (matches market_data._TICK_DP).
_PRICE_DP = {"index": 2, "forex": 5, "crypto": 2, "metal": 2, "stock": 2}


def _fmt_price(price, asset_class: str) -> str:
    if price is None:
        return "—"
    dp = _PRICE_DP.get(asset_class, 2)
    return f"${price:,.{dp}f}"


def _signal_class(label: str) -> str:
    l = (label or "").lower()
    if any(w in l for w in ["bull", "buy", "up", "strong up", "above", "positive", "trending"]):
        return "pos"
    if any(w in l for w in ["bear", "sell", "down", "strong down", "below", "negative"]):
        return "neg"
    return "neut"


def _action_class(action: str) -> str:
    a = (action or "").upper()
    if "BUY" in a or "LONG" in a:   return "action-buy"
    if "SELL" in a or "SHORT" in a: return "action-sell"
    if "AWAY" in a or "AVOID" in a: return "action-avoid"
    return "action-wait"


# ── Section builders ──────────────────────────────────────────────────────────

def _build_scorecard(signal_scores: dict, tech_summaries: list) -> str:
    """Deterministic Signal Scorecard — one card per pair: 0-100 score, plain
    suggestion label, and the top reasons behind it (see signal_score.py)."""
    if not signal_scores:
        return ""
    order = {t["symbol"]: i for i, t in enumerate(tech_summaries)}
    # Rank by conviction (distance from 50) so strong bearish setups sort with strong bullish ones.
    rows = sorted(signal_scores.values(), key=lambda s: (-abs(s["score"] - 50), order.get(s["symbol"], 0)))

    cards = ""
    for s in rows:
        cls = _action_class(s["label"])
        fill_var = {"action-buy": "var(--pos)", "action-sell": "var(--neg)",
                    "action-avoid": "var(--avoid)"}.get(cls, "var(--neut)")
        reasons_html = "".join(f"<li>{_esc(r)}</li>" for r in s.get("reasons", [])[:3])
        cards += f"""
<div class="score-card">
  <div class="score-hdr">
    <span class="score-sym">{_esc(s['symbol'])}</span>
    <span class="action-badge {cls}">{_esc(s['label'])}</span>
  </div>
  <div class="score-bar-wrap">
    <div class="score-bar"><div class="score-fill" style="width:{s['score']}%;background:{fill_var}"></div></div>
    <span class="score-num">{s['score']}/100</span>
  </div>
  <ul class="score-reasons">{reasons_html}</ul>
</div>"""
    return cards


def _build_updates(updates: list) -> str:
    """What changed versus the previous report, per pair (see plan_tracker.py)."""
    if not updates:
        return ""
    cls = {"NEW SIGNAL": "pos", "STILL VALID": "pos", "IN PROGRESS": "pos", "REPOSITIONED": "neut",
           "IN PROGRESS - UPDATED LEVELS": "neut", "FLIPPED": "neg", "REVERSAL": "neg"}
    rows = ""
    for u in updates:
        n = u["new"]
        plan = ""
        if n.get("dir"):
            tps = " / ".join(f"{n[k]:.6g}" for k in ("tp1", "tp2", "tp3") if n.get(k) is not None)
            plan = f"{n['dir'].upper()} entry {n['entry']:.6g} · stop {n['stop']:.6g} · targets {tps}"
        rows += (f'<tr><td>{_esc(u["symbol"])}</td>'
                 f'<td><span class="sig-badge {cls.get(u["label"], "neut")}">{_esc(u["label"])}</span></td>'
                 f'<td>{_esc(u["prior"] or "no earlier plan")}</td><td>{_esc(u["note"])}</td><td>{plan or "—"}</td></tr>')
    return ('<table class="raw-table sig-table"><thead><tr><th>Pair</th><th>Update</th><th>Last report</th>'
            f'<th>Note</th><th>Current plan</th></tr></thead><tbody>{rows}</tbody></table>')


def _build_entry_scan(entry_scans: dict) -> str:
    """Lower-timeframe entry table: is a closed trigger candle at a zone right now?"""
    if not entry_scans:
        return ""
    cls = {"ENTRY PRESENT": "pos", "COUNTER-TREND": "neut", "AT ZONE - AWAITING TRIGGER": "neut"}
    rows = ""
    for sym, sc in entry_scans.items():
        for r in sc["rows"]:
            st = r["status"]
            if st in ("ENTRY PRESENT", "COUNTER-TREND"):
                tgt = f"{r['target']:.6g}" if r.get("target") else "—"
                detail = (f"{r['dir'].upper()} {r['pattern'].replace('_', ' ')}, closed {r['bars_ago']} bar(s) ago "
                          f"at {_esc(r['trigger_zone'])}<br>entry {r['entry']:.6g} · stop {r['stop']:.6g} · "
                          f"target {tgt}" + (f" ({r['rr']}R)" if r.get("rr") else ""))
            else:
                detail = (f"nearest zone {_esc(r['zone'])}, {r['zone_dist_atr']} ATR away" if r.get("zone") else "—")
            rows += (f'<tr><td>{_esc(sym)}</td><td>{r["tf"].upper()}</td>'
                     f'<td><span class="sig-badge {cls.get(st, "neut")}">{_esc(st)}</span></td><td>{detail}</td></tr>')
    return ('<table class="raw-table sig-table"><thead><tr><th>Pair</th><th>TF</th><th>Status</th><th>Detail</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def _build_signals_table(live_setups: list, watch_zones: list, tech_summaries: list) -> str:
    """Straight signals: entry/exit + whether it's ready to trade now or still
    waiting. LIVE EXECUTION rows come from live_setups.py (trigger candle already
    closed); ARMED/PENDING rows come from watch_zones.py (zone identified, price
    hasn't finished acting on it yet)."""
    live_setups = live_setups or []
    watch_zones = watch_zones or []
    if not live_setups and not watch_zones:
        return ""

    dp = {ts["symbol"]: _PRICE_DP.get(ts.get("asset_class"), 2) for ts in tech_summaries}

    def _px(sym, v):
        return f"{v:,.{dp.get(sym, 2)}f}" if v is not None else "—"

    rows = []
    for s in live_setups:
        sym = s["pair"]
        st = s.get("stats") or {}
        edge = (f"win {st['win_rate']*100:.0f}% · {st['expectancy_r']:+.2f}R · "
                f"{'OOS survived' if st.get('oos_survivor') else 'OOS failed' if st.get('oos_tested') else 'unproven'}"
                if st else "no historical sample")
        tgt = s.get("zone_to_zone_target")
        targets = _px(sym, tgt) + " (zone)" if tgt is not None else " / ".join(_px(sym, t) for t in s.get("fixed_targets", []))
        rows.append({
            "sort": (0, -s.get("confluence", 0)),
            "status": "LIVE EXECUTION", "cls": "sig-live",
            "symbol": sym, "tf": s["tf"].upper(), "dir": s["dir"].upper(),
            "entry": _px(sym, s.get("entry")), "stop": _px(sym, s.get("stop")),
            "targets": targets, "confluence": s.get("confluence"),
            "note": f"{s['setup']} · {edge}",
        })
    for z in watch_zones:
        sym = z["pair"]
        rows.append({
            "sort": (1 if z["status"] == "ARMED" else 2, -z.get("confluence", 0)),
            "status": z["status"], "cls": "sig-armed" if z["status"] == "ARMED" else "sig-pending",
            "symbol": sym, "tf": z["tf"].upper(), "dir": z["dir"].upper(),
            "entry": _px(sym, z.get("level")), "stop": _px(sym, z.get("illustrative_stop")),
            "targets": "—", "confluence": z.get("confluence"),
            "note": z.get("note", ""),
        })
    rows.sort(key=lambda r: r["sort"])

    body = "".join(f"""
<tr>
  <td><span class="sig-badge {r['cls']}">{_esc(r['status'])}</span></td>
  <td class="raw-tf">{_esc(r['symbol'])}</td>
  <td>{_esc(r['tf'])}</td>
  <td class="{'pos' if r['dir']=='LONG' else 'neg'}">{_esc(r['dir'])}</td>
  <td>{_esc(r['entry'])}</td>
  <td>{_esc(r['stop'])}</td>
  <td>{_esc(r['targets'])}</td>
  <td>{r['confluence']}</td>
  <td class="sig-note">{_esc(r['note'])}</td>
</tr>""" for r in rows)

    return f"""
<div class="raw-table-wrap">
<table class="raw-table sig-table">
  <thead><tr>
    <th>Status</th><th>Pair</th><th>TF</th><th>Dir</th><th>Entry</th><th>Stop</th>
    <th>Target</th><th>Conf</th><th>Note</th>
  </tr></thead>
  <tbody>{body}</tbody>
</table>
</div>"""


def _feeds_html(c: dict | None) -> str:
    """'Feeds' row: execution source, context-feed agreement and price gap."""
    if not c:
        return ""
    cls = {"confirmed": "pos", "conflict": "neg"}.get(c.get("consensus"), "neut")
    chips = [f'<span class="sig-chip {cls}"><span class="sig-lbl">Feeds</span> '
             f'{_esc((c.get("consensus") or "n/a").upper())}</span>']
    for r in c.get("feeds", []):
        tr = f' · {_esc(r["trend_label"])} ({r["agreement"]})' if r.get("trend_label") else ""
        chips.append(f'<span class="sig-chip neut" title="Context only, not a level to trade">'
                     f'{_esc(r["ticker"])} {r["gap_pct"]:+.2f}%{tr}</span>')
    if c.get("volume"):
        v = c["volume"]
        chips.append(f'<span class="sig-chip neut"><span class="sig-lbl">Real vol</span> {_esc(v["read"])} ({v["ratio"]}x)</span>')
    for fl in c.get("flags", []):
        chips.append(f'<span class="sig-chip neg">⚠ {_esc(fl)}</span>')
    src = "MT5 broker" if c.get("exec_source") == "mt5" else _esc(c.get("exec_source") or "?")
    if c.get("fallback"):
        src = f"⚠ APPROXIMATE ({src}, MT5 unavailable)"
    return (f'<div class="signals-row"><span class="sig-chip {"neg" if c.get("fallback") else "pos"}">'
            f'<span class="sig-lbl">Prices from</span> {src}</span>{"".join(chips)}</div>')


def _positions_html(s: dict | None, currency: str = "") -> str:
    """'Your trades' row: live MT5 positions, working orders and last-24h results."""
    if not s or not (s.get("open") or s.get("pending") or s.get("closed")):
        return ""
    chips = []
    for p in s.get("open", []):
        cls = "pos" if p["pnl"] >= 0 else "neg"
        r = f" · {p['r']:+.2f}R" if p.get("r") is not None else ""
        sl = p["sl"] if p.get("sl") else "⚠ NO SL"
        chips.append(f'<span class="sig-chip {cls}"><span class="sig-lbl">Open</span> {p["side"]} {p["lots"]} @ '
                     f'{p["entry"]} · SL {sl} · {p["pnl"]:+.2f} {_esc(currency)}{r}</span>')
    for o in s.get("pending", []):
        chips.append(f'<span class="sig-chip neut"><span class="sig-lbl">Order</span> {_esc(o["kind"])} '
                     f'{o["lots"]} @ {o["price"]}</span>')
    for c in s.get("closed", []):
        cls = "pos" if c["pnl"] >= 0 else "neg"
        chips.append(f'<span class="sig-chip {cls}"><span class="sig-lbl">Closed 24h</span> {c["trades"]} '
                     f'{c["side"]} · {c["avg_entry"]} → {c["avg_exit"]} · {c["pnl"]:+.2f} {_esc(currency)}</span>')
    return f'<div class="signals-row"><span class="sig-chip neut"><span class="sig-lbl">Your trades</span> MT5</span>{"".join(chips)}</div>'


def _build_briefing_cards(tech_summaries, sent_map, per_symbol, analysis_text: str, trends: dict = None,
                          cross_checks: dict = None, positions: dict = None) -> str:
    """
    Per-pair trade briefing cards.
    Alignment is computed from live indicator data.
    The AI analysis text is displayed below as the 'reasoning'.
    """
    cards = ""
    for tech in tech_summaries:
        sym   = tech["symbol"]
        price = tech.get("current_price")
        tfs   = tech.get("timeframes", {})
        daily = tfs.get("1d", {})
        sent  = sent_map.get(sym, {})
        ext   = per_symbol.get(sym, {})

        # Price & change
        chg     = daily.get("change_pct", 0) or 0
        chg_cls = "pos" if chg > 0 else "neg" if chg < 0 else ""
        price_s = _fmt_price(price, tech.get("asset_class"))

        # TF alignment
        bull, bear, align_label = _tf_alignment(tfs)
        align_cls = "pos" if "Bullish" in align_label else "neg" if "Bearish" in align_label else "neut"
        tf_count  = bull + bear
        align_bar = ""
        if tf_count > 0:
            bull_pct = round(bull / tf_count * 100)
            align_bar = f"""
            <div class="align-bar-wrap">
              <div class="align-bar">
                <div class="align-bull" style="width:{bull_pct}%"></div>
                <div class="align-bear" style="width:{100-bull_pct}%"></div>
              </div>
              <span class="align-label {align_cls}">{bull} bull / {bear} bear across {tf_count} TFs — {align_label}</span>
            </div>"""

        # Key signals for "what aligns"
        signals = []
        ema_trend = daily.get("ema_trend","")
        if ema_trend: signals.append(("EMA", ema_trend, _signal_class(ema_trend)))
        macd = daily.get("macd_signal","")
        if macd: signals.append(("MACD", macd, _signal_class(macd)))
        rsi_val = daily.get("rsi")
        rsi_sig = daily.get("rsi_signal","")
        if rsi_val: signals.append(("RSI", f"{rsi_val} — {rsi_sig}", _signal_class(rsi_sig)))
        adx_val = daily.get("adx")
        adx_str = daily.get("trend_strength","")
        if adx_val: signals.append(("ADX", f"{adx_val} {adx_str}", _signal_class(adx_str)))
        bb_sig = daily.get("bb_signal","")
        if bb_sig: signals.append(("BB", bb_sig, _signal_class(bb_sig)))
        vol_sig = daily.get("volume_signal","")
        if vol_sig: signals.append(("Volume", vol_sig, _signal_class(vol_sig)))

        sup = daily.get("support", [])
        res = daily.get("resistance", [])

        signals_html = "".join(
            f'<span class="sig-chip {cls}"><span class="sig-lbl">{lbl}</span> {val}</span>'
            for lbl, val, cls in signals
        )
        sr_html = ""
        if sup: sr_html += f'<span class="sig-chip neut">Support {sup[0]}</span>'
        if res: sr_html += f'<span class="sig-chip neut">Resistance {res[0]}</span>'

        # Analyst consensus
        rec = ext.get("recommendation")
        rec_html = ""
        if rec:
            rc = "pos" if rec["consensus"] == "Buy" else "neg" if rec["consensus"] == "Sell" else "neut"
            rec_html = f'<span class="sig-chip {rc}">Analyst: {rec["consensus"]} ({rec["bull_pct"]}% bull)</span>'

        # Earnings
        earn_html = ""
        if ext.get("earnings_date"):
            earn_html = f'<span class="sig-chip neut">Earnings: {ext["earnings_date"]}</span>'

        # Sentiment badge — only shown when we actually scored headlines.
        # No real data → drop the badge rather than print a misleading "Neutral".
        s_label = sent.get("label")
        if sent.get("available") and s_label:
            s_cls  = "bull" if s_label == "Bullish" else "bear" if s_label == "Bearish" else "neut"
            sentiment_badge = f'<span class="{s_cls} badge">Sentiment: {s_label}</span>'
        else:
            sentiment_badge = ""

        tr = (trends or {}).get(sym, {})
        if tr.get("available"):
            t_cls = "bull" if tr["score"] >= 25 else "bear" if tr["score"] <= -25 else "neut"
            trend_badge = f'<span class="{t_cls} badge" title="{_esc(" | ".join(tr["reasons"]))}">Trend: {_esc(tr["label"])} ({tr["score"]:+d})</span>'
        else:
            trend_badge = ""

        cards += f"""
<div class="brief-card" id="card-{sym}">
  <div class="brief-hdr">
    <div class="brief-sym-block">
      <span class="brief-sym">{sym}</span>
      <span class="brief-price">{price_s} <span class="{chg_cls}">({chg:+.2f}%)</span></span>
    </div>
    {trend_badge}{sentiment_badge}
  </div>

  {align_bar}

  <div class="signals-row">
    {signals_html}
    {sr_html}
    {rec_html}
    {earn_html}
  </div>
  {_feeds_html((cross_checks or {}).get(sym))}
  {_positions_html((positions or {}).get("per_symbol", {}).get(sym), (positions or {}).get("account", {}).get("currency", ""))}
</div>"""

    return cards


def _build_data_cards(tech_summaries, per_symbol, r_results_raw) -> str:
    """Compact metric cards: Hurst regime + GARCH vol per pair."""
    cards = ""
    for tech in tech_summaries:
        sym   = tech["symbol"]
        price = tech.get("current_price")
        r     = r_results_raw.get(sym, {})
        if not r:
            continue

        hurst       = r.get("hurst")
        regime      = r.get("hurst_regime", "")
        garch_1d    = r.get("garch_daily_vol_pct")
        garch_ann   = r.get("garch_annual_vol_pct")
        vol_regime  = r.get("vol_regime","")
        squeeze     = r.get("squeeze", False)
        adx_r       = r.get("adx")
        di_bias     = r.get("di_bias","")
        di_spread   = r.get("di_spread")
        stop_1x     = r.get("stop_1x_atr")
        stop_2x     = r.get("stop_2x_atr")
        rsi_14      = r.get("rsi_14")
        ema_trend   = r.get("ema_trend","")

        regime_cls = "pos" if "Trending" in regime else "neg" if "Mean" in regime else "neut"
        vol_cls    = "neg" if vol_regime == "Expanding" else "pos" if vol_regime == "Contracting" else "neut"
        bias_cls   = "pos" if di_bias == "Bullish" else "neg"

        squeeze_badge = '<span class="squeeze-badge">⚡ BB SQUEEZE</span>' if squeeze else ""

        # Provenance: which source produced the candles + price, and any cross-source divergence
        srcs = tech.get("sources") or {}
        _abbr = lambda s: {"twelvedata": "TD", "yfinance": "YF"}.get(s, s or "—")
        prov = " + ".join(_abbr(s) for s in sorted(set(srcs.values()))) or "—"
        price_src = _abbr(tech.get("current_price_source"))
        prov_badge = (
            f'<span style="font-size:10px;color:#9aa;border:1px solid #333;border-radius:6px;'
            f'padding:1px 6px;margin-left:6px" title="Candle source(s) · price source">'
            f'⛁ {prov} · px {price_src}</span>'
        )
        div = tech.get("divergence")
        div_row = ""
        if div and div.get("flag"):
            div_row = (
                f'<div class="dc-row"><span class="dc-lbl">⚠ Source divergence</span>'
                f'<span class="neg">{div["pct"]}% — TD {div["twelvedata"]} / YF {div["yfinance"]}</span></div>'
            )

        rows = div_row
        if hurst is not None:
            rows += f'<div class="dc-row"><span class="dc-lbl">Hurst</span><span class="{regime_cls}">{hurst} — {regime}</span></div>'
        if garch_1d is not None:
            rows += f'<div class="dc-row"><span class="dc-lbl">GARCH Vol</span><span class="{vol_cls}">{garch_1d}%/day · {garch_ann}%/yr · {vol_regime}</span></div>'
        if adx_r is not None:
            rows += f'<div class="dc-row"><span class="dc-lbl">ADX / DI</span><span class="{bias_cls}">ADX {adx_r} · {di_bias} (spread {di_spread:+.1f})</span></div>'
        if stop_1x is not None and price:
            rows += f'<div class="dc-row"><span class="dc-lbl">ATR Stops</span><span class="neut">1× {stop_1x} · 2× {stop_2x}</span></div>'
        if rsi_14 is not None:
            rsi_cls = "neg" if rsi_14 > 70 else "pos" if rsi_14 < 30 else "neut"
            rows += f'<div class="dc-row"><span class="dc-lbl">RSI (14)</span><span class="{rsi_cls}">{rsi_14} — {r.get("rsi_signal","")}</span></div>'
        if ema_trend:
            rows += f'<div class="dc-row"><span class="dc-lbl">EMA Trend</span><span class="{_signal_class(ema_trend)}">{ema_trend}</span></div>'

        cards += f"""
<div class="dc-card">
  <div class="dc-hdr">
    <span class="dc-sym">{sym}</span>
    {prov_badge}
    {squeeze_badge}
  </div>
  {rows}
</div>"""

    return cards


def _build_econ_cards(econ_cal: list) -> str:
    if not econ_cal:
        return ""
    items = ""
    for e in econ_cal[:8]:
        impact = e.get("impact","").lower()
        imp_cls = "neg" if impact == "high" else "neut" if impact == "medium" else "pos"
        est  = e.get("estimate","")
        prev = e.get("previous","")
        detail = f"Est: {est} · Prev: {prev}" if est else (f"Prev: {prev}" if prev else "")
        items += f"""
<div class="econ-card">
  <div class="econ-date">{_esc(e.get("date","")[:16])}</div>
  <div class="econ-event">{_esc(e.get("event",""))}</div>
  <div class="econ-meta">
    <span class="econ-country">{_esc(e.get("country",""))}</span>
    <span class="{imp_cls} badge">{impact.upper()}</span>
    {f'<span class="econ-detail">{_esc(detail)}</span>' if detail else ""}
  </div>
</div>"""
    return items


def _build_sector_cards(sectors: dict) -> str:
    if not sectors:
        return ""
    items = ""
    for name, perf in sectors.items():
        rt  = perf.get("realtime","")
        cls = "pos" if rt.startswith("+") else "neg" if rt.startswith("-") else "neut"
        items += f"""
<div class="sector-card">
  <div class="sector-name">{_esc(name)}</div>
  <div class="sector-rt {cls}">{_esc(rt)}</div>
  <div class="sector-sub">1D: {_esc(perf.get("1d",""))}  ·  5D: {_esc(perf.get("5d",""))}</div>
</div>"""
    return items


def _build_exhaustion_card(exhaustion_data: dict) -> str:
    """One dc-card per symbol showing exhaustion confluence signal and per-TF table."""
    if not exhaustion_data:
        return ""
    cards = ""
    for sym, ed in exhaustion_data.items():
        signal             = ed.get("confluence_signal", "NONE")
        higher_tf_confirms = ed.get("higher_tf_confirms", False)
        dominant_condition = ed.get("dominant_condition", "N/A")
        explanation        = ed.get("confluence_explanation", "")
        per_timeframe      = ed.get("per_timeframe", {})
        bottom_weight      = ed.get("bottom_weight", 0)
        top_weight         = ed.get("top_weight", 0)

        # Signal badge color
        if "BOTTOM" in signal:
            badge_bg = "#1b5e20"
        elif "TOP" in signal:
            badge_bg = "#b71c1c"
        elif signal == "ERROR":
            badge_bg = "#e65100"
        else:
            badge_bg = "#424242"

        # Higher-TF pill
        if higher_tf_confirms:
            htf_bg    = "rgba(27,94,32,0.30)"
            htf_color = "#4caf50"
            htf_text  = "Higher TF: ✓ Confirms"
        else:
            htf_bg    = "rgba(255,255,255,.06)"
            htf_color = "#6b7280"
            htf_text  = "Higher TF: ✗ No Confirm"

        # Interpretation (italic, generated from signal + higher_tf_confirms)
        if "STRONG" in signal and higher_tf_confirms:
            interp = "Potential reversal — treat with high conviction."
        elif "STRONG" in signal:
            interp = "Counter-trend bounce only — no higher TF confirmation."
        elif "WEAK" in signal:
            interp = "Early warning only — do not trade alone."
        else:
            interp = "No exhaustion detected — trend continuation likely."

        # Weights row (only if anything scored)
        scores_html = ""
        if bottom_weight > 0 or top_weight > 0:
            scores_html = (
                '<div class="dc-row">'
                '<span class="dc-lbl">Weights</span>'
                f'<span style="font-size:.76rem">'
                f'<span style="color:#4caf50">btm {bottom_weight}</span>'
                f' &middot; <span style="color:#ef5350">top {top_weight}</span>'
                '</span></div>'
            )

        # Per-TF table rows
        tf_rows = ""
        for tf, r in per_timeframe.items():
            sig  = r.get("signal", "NONE")
            rsi5 = r.get("rsi5")
            z    = r.get("z_score")
            lwr  = r.get("lower_wick_ratio") or 0
            uwr  = r.get("upper_wick_ratio") or 0
            wick_pct = f"{max(lwr, uwr) * 100:.0f}%"
            vol  = r.get("vol_spike", False)

            if "BOTTOM" in sig:
                row_bg   = "background:rgba(27,94,32,0.15)"
                sig_txt  = "BOTTOM"
                sig_col  = "#4caf50"
            elif "TOP" in sig:
                row_bg   = "background:rgba(183,28,28,0.15)"
                sig_txt  = "TOP"
                sig_col  = "#ef5350"
            else:
                row_bg   = ""
                sig_txt  = "&mdash;"
                sig_col  = "#526070"

            rsi5_s  = f"{rsi5:.1f}" if rsi5 is not None else "&mdash;"
            z_s     = f"{z:.2f}"    if z    is not None else "&mdash;"
            vol_col = "#4caf50" if vol else "#526070"
            vol_txt = "Y" if vol else "N"

            tf_rows += (
                f'<tr style="{row_bg}">'
                f'<td style="padding:2px 6px;color:var(--accent);font-family:monospace;font-weight:700">{tf.upper()}</td>'
                f'<td style="padding:2px 6px;color:{sig_col}">{sig_txt}</td>'
                f'<td style="padding:2px 6px;text-align:right">{rsi5_s}</td>'
                f'<td style="padding:2px 6px;text-align:right">{z_s}</td>'
                f'<td style="padding:2px 6px;text-align:right">{wick_pct}</td>'
                f'<td style="padding:2px 6px;text-align:center;color:{vol_col}">{vol_txt}</td>'
                '</tr>'
            )

        cards += f"""
<div class="dc-card">
  <div class="dc-hdr">
    <span class="dc-sym">{_esc(sym)}</span>
    <span style="background:{badge_bg};color:#fff;font-size:.7rem;font-weight:700;padding:3px 10px;border-radius:20px;text-transform:uppercase;letter-spacing:.5px;white-space:nowrap">{_esc(signal.replace('_',' '))}</span>
  </div>
  <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:2px">
    <span style="font-size:.7rem;padding:2px 8px;border-radius:10px;background:{htf_bg};color:{htf_color}">{htf_text}</span>
    <span style="font-size:.7rem;padding:2px 8px;border-radius:10px;background:rgba(255,255,255,.05);color:var(--lbl)">Driver: {_esc(dominant_condition)}</span>
  </div>
  {scores_html}
  <div style="overflow-x:auto;margin-top:4px">
    <table style="width:100%;border-collapse:collapse;font-size:.72rem;color:var(--txt)">
      <thead>
        <tr style="color:var(--lbl);font-size:.68rem;text-transform:uppercase;letter-spacing:.4px">
          <th style="text-align:left;padding:2px 6px;border-bottom:1px solid var(--border)">TF</th>
          <th style="text-align:left;padding:2px 6px;border-bottom:1px solid var(--border)">Signal</th>
          <th style="text-align:right;padding:2px 6px;border-bottom:1px solid var(--border)">RSI</th>
          <th style="text-align:right;padding:2px 6px;border-bottom:1px solid var(--border)">Z</th>
          <th style="text-align:right;padding:2px 6px;border-bottom:1px solid var(--border)">Wick%</th>
          <th style="text-align:center;padding:2px 6px;border-bottom:1px solid var(--border)">Vol</th>
        </tr>
      </thead>
      <tbody>{tf_rows}</tbody>
    </table>
  </div>
  <div style="font-size:.76rem;color:#aaa;line-height:1.5;margin-top:4px;padding-top:8px;border-top:1px solid rgba(255,255,255,.04)">{_esc(explanation)}</div>
  <div style="font-size:.7rem;font-style:italic;color:var(--lbl);padding-top:6px;border-top:1px solid rgba(255,255,255,.04)">{_esc(interp)}</div>
</div>"""

    return cards


def _build_raw_section(tech_summaries, sent_map, per_symbol) -> str:
    """Full indicator tables + linked news per pair (collapsed by default)."""
    blocks = ""
    for tech in tech_summaries:
        sym  = tech["symbol"]
        tfs  = tech.get("timeframes", {})
        sent = sent_map.get(sym, {})
        ext  = per_symbol.get(sym, {})

        # Indicator table
        tf_rows = ""
        for tf in ["1wk","1d","4h","1h","15m","5m"]:
            d = tfs.get(tf)
            if not d:
                continue
            cells = ""
            for key, label in [
                ("rsi","RSI"), ("rsi_signal","RSI Sig"), ("macd_signal","MACD"),
                ("ema_trend","EMA Trend"), ("adx","ADX"), ("trend_strength","ADX Str"),
                ("bb_signal","BB"), ("stoch_signal","Stoch"), ("volume_signal","Vol"),
                ("atr_pct","ATR%"), ("support","Sup"), ("resistance","Res"),
            ]:
                v = d.get(key)
                if v is None: continue
                if isinstance(v, list): v = ", ".join(str(x) for x in v[:3])
                cells += f"<td>{_esc(v)}</td>"
            tf_rows += f"<tr><td class='raw-tf'>{tf.upper()}</td>{cells}</tr>"

        # News with links
        news_items = ""
        fh_news = ext.get("news", [])
        if fh_news:
            for n in fh_news[:5]:
                url  = n.get("url","#") or "#"
                hl   = _esc(n.get("headline",""))
                src  = _esc(n.get("source","Finnhub"))
                ns   = n.get("sentiment","")
                nc   = "bull" if ns=="Bullish" else "bear" if ns=="Bearish" else "neut"
                dt   = n.get("datetime","")
                news_items += f"""
<div class="raw-news-item">
  <span class="{nc} badge">{_esc(ns) or "—"}</span>
  <a href="{url}" target="_blank" rel="noopener">{hl}</a>
  <span class="raw-src">— {src}{f' · {dt[:10]}' if dt else ''}</span>
</div>"""
        else:
            for n in sent.get("news", [])[:5]:
                url  = n.get("link","#") or "#"
                hl   = _esc(n.get("title",""))
                pub  = _esc(n.get("publisher","Yahoo Finance"))
                ns   = n.get("sentiment","")
                nc   = "bull" if ns=="Bullish" else "bear" if ns=="Bearish" else "neut"
                dt   = n.get("time","")
                news_items += f"""
<div class="raw-news-item">
  <span class="{nc} badge">{_esc(ns) or "—"}</span>
  <a href="{url}" target="_blank" rel="noopener">{hl}</a>
  <span class="raw-src">— {pub}{f' · {dt}' if dt else ''}</span>
</div>"""

        blocks += f"""
<details class="raw-block">
  <summary class="raw-sym">{sym} — full data</summary>
  <div class="raw-inner">
    <div class="raw-table-wrap">
      <table class="raw-table">
        <thead><tr>
          <th>TF</th><th>RSI</th><th>RSI Sig</th><th>MACD</th><th>EMA Trend</th>
          <th>ADX</th><th>ADX Str</th><th>BB</th><th>Stoch</th><th>Vol</th><th>ATR%</th><th>Support</th><th>Resistance</th>
        </tr></thead>
        <tbody>{tf_rows}</tbody>
      </table>
    </div>
    <div class="raw-news">
      <div class="raw-news-title">News Sources</div>
      {news_items or '<span class="neut">No news available</span>'}
    </div>
  </div>
</details>"""

    return blocks


# ── Main entry point ──────────────────────────────────────────────────────────

def generate_report(
    analysis: dict,
    tech_summaries: list,
    sentiments: list,
    external_data: dict = None,
    mkt_status: dict = None,
    r_results: dict = None,
    exhaustion_data: dict = None,
    signal_scores: dict = None,
    data_source: str = "standard",
    live_setups: list = None,
    watch_zones: list = None,
    trends: dict = None,
    entry_scans: dict = None,
    updates: list = None,
    cross_checks: dict = None,
    positions: dict = None,
) -> str:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(REPORTS_DIR, f"report_{ts}.html")

    sent_map   = {s["symbol"]: s for s in sentiments}
    ext        = external_data or {}
    per_symbol = ext.get("per_symbol", {})
    sectors    = ext.get("sectors", {})
    econ_cal   = ext.get("econ_calendar", [])
    ms         = mkt_status or {}
    us         = ms.get("us_equities", {})
    us_phase   = us.get("phase", "")
    us_status  = us.get("status", "")
    us_note    = us.get("note", "")
    fx_note    = ms.get("forex", {}).get("note", "")
    sessions   = ", ".join(ms.get("sessions", []))
    r_raw      = r_results or {}

    status_color = {
        "open": "#1DB954", "premarket": "#D4B25A", "afterhours": "#D4B25A"
    }.get(us_phase, "#ef4444")

    now_str        = datetime.now().strftime("%A, %B %d, %Y · %I:%M %p")
    pairs_analyzed = analysis.get("pairs_analyzed", len(tech_summaries))
    model          = analysis.get("model", "Claude")
    provider       = analysis.get("provider", "api")
    tokens_in      = analysis.get("input_tokens", 0)
    tokens_out     = analysis.get("output_tokens", 0)

    analysis_html    = _md_to_html(analysis.get("analysis", "No analysis available."))
    scorecard_cards  = _build_scorecard(signal_scores or {}, tech_summaries)
    entry_scan_html  = _build_entry_scan(entry_scans or {})
    updates_html     = _build_updates(updates or [])
    signals_table    = _build_signals_table(live_setups or [], watch_zones or [], tech_summaries)
    source_label     = ("MetaTrader 5 broker prices (context: Twelve Data spot + yfinance futures)"
                        if data_source == "mt5" else "Standard (yfinance + Twelve Data), may differ from your broker")
    briefing_cards   = _build_briefing_cards(tech_summaries, sent_map, per_symbol, analysis.get("analysis",""), trends,
                                             cross_checks, positions)
    exhaustion_cards = _build_exhaustion_card(exhaustion_data or {})
    data_cards       = _build_data_cards(tech_summaries, per_symbol, r_raw)
    econ_cards       = _build_econ_cards(econ_cal)
    sector_cards     = _build_sector_cards(sectors)
    raw_blocks       = _build_raw_section(tech_summaries, sent_map, per_symbol)

    mkt_news = ext.get("market_news", [])
    mkt_news_html = ""
    for h in mkt_news[:6]:
        mkt_news_html += f'<div class="mkt-news-item">— {_esc(h)}</div>'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{BRAND_NAME} — Grid Archive Report · {datetime.now().strftime('%b %d %Y')}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root{{
  --bg:#04060A;--surface:#070B10;--surface2:#0B1118;
  --accent:#1DB954;--accent-bright:#2BFF88;--accent2:#D4B25A;
  --pos:#1DB954;--neg:#ef4444;--neut:#D4B25A;
  --txt:#F2F6F4;--lbl:#6B7E78;--border:rgba(29,185,84,0.16);
  --buy:#1DB954;--sell:#ef4444;--wait:#D4B25A;--avoid:#6b7280;
  --gold:#D4B25A;--gold-bright:#F4D77E;
}}
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Inter',-apple-system,system-ui,sans-serif;background:var(--bg);color:var(--txt);line-height:1.6;font-size:14px}}
a{{color:var(--accent);text-decoration:none}}a:hover{{text-decoration:underline}}
h2{{font-family:'Space Grotesk',sans-serif;text-transform:uppercase;letter-spacing:.06em;color:var(--accent);font-size:1.1rem;margin-bottom:18px;padding-bottom:10px;border-bottom:1px solid var(--border)}}
h3{{color:var(--gold-bright);font-size:1rem;margin:14px 0 6px}}
h4{{color:var(--accent-bright);font-size:.9rem;margin:10px 0 4px}}
strong{{color:#fff}} em{{color:var(--gold)}}

/* ── Header ── */
.header{{background:linear-gradient(160deg,#0B1118,#04060A);border-bottom:2px solid var(--accent);padding:32px 24px;text-align:center}}
.header-brand{{display:flex;align-items:center;justify-content:center;gap:14px}}
.header-logo{{width:46px;height:46px;border-radius:10px;object-fit:cover;box-shadow:0 0 0 1px var(--border)}}
.header h1{{font-family:'Anton',sans-serif;font-size:2rem;color:var(--txt);letter-spacing:4px;text-transform:uppercase;font-weight:400}}
.header h1 .hl{{color:var(--accent)}}
.header .tagline{{font-family:'Space Grotesk',sans-serif;color:var(--gold);font-size:.8rem;margin-top:6px;letter-spacing:2px;text-transform:uppercase}}
.meta-row{{display:flex;justify-content:center;gap:24px;flex-wrap:wrap;margin-top:14px;font-size:.78rem;color:var(--lbl)}}
.meta-row span strong{{color:var(--txt)}}
.status-pill{{display:inline-flex;align-items:center;gap:8px;margin-top:14px;padding:8px 20px;background:rgba(0,0,0,.35);border:1px solid var(--border);border-radius:30px;font-size:.8rem}}
.sdot{{width:9px;height:9px;border-radius:50%;flex-shrink:0}}
.sep{{color:var(--border)}}

/* ── Layout ── */
.container{{max-width:1440px;margin:0 auto;padding:28px 20px}}
.section{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:28px;margin-bottom:24px}}

/* ── AI Analysis ── */
.analysis-prose{{font-size:.9rem;line-height:1.9;color:#b8cad8}}
.analysis-prose hr{{border:none;border-top:1px solid var(--border);margin:16px 0}}

/* ── Briefing cards ── */
.brief-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:18px}}
.brief-card{{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:20px;display:flex;flex-direction:column;gap:12px}}
.brief-hdr{{display:flex;justify-content:space-between;align-items:flex-start}}
.brief-sym-block{{display:flex;flex-direction:column;gap:2px}}
.brief-sym{{font-size:1.5rem;font-weight:800;color:var(--accent);letter-spacing:1px}}
.brief-price{{font-size:.88rem;color:var(--txt)}}
.align-bar-wrap{{display:flex;flex-direction:column;gap:4px}}
.align-bar{{height:5px;border-radius:3px;overflow:hidden;background:var(--neg);display:flex}}
.align-bull{{background:var(--pos);transition:width .4s}}
.align-bear{{background:var(--neg)}}
.align-label{{font-size:.78rem;font-weight:600}}
.signals-row{{display:flex;flex-wrap:wrap;gap:6px}}
.sig-chip{{font-size:.75rem;padding:3px 9px;border-radius:20px;background:rgba(255,255,255,.04);border:1px solid var(--border);display:flex;gap:5px;align-items:center}}
.sig-chip .sig-lbl{{color:var(--lbl);font-size:.7rem;text-transform:uppercase;letter-spacing:.5px}}
.sig-chip.pos{{border-color:rgba(16,185,129,.3);color:var(--pos)}}
.sig-chip.neg{{border-color:rgba(239,68,68,.3);color:var(--neg)}}
.sig-chip.neut{{border-color:rgba(245,158,11,.3);color:var(--neut)}}

/* ── Signal scorecard ── */
.score-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px}}
.score-card{{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:10px}}
.score-hdr{{display:flex;justify-content:space-between;align-items:center}}
.score-sym{{font-size:1.1rem;font-weight:800;color:var(--accent);letter-spacing:.5px}}
.action-badge{{font-size:.7rem;font-weight:700;padding:3px 10px;border-radius:12px;text-transform:uppercase;letter-spacing:.5px;white-space:nowrap}}
.action-buy{{background:rgba(16,185,129,.15);color:var(--buy);border:1px solid rgba(16,185,129,.35)}}
.action-sell{{background:rgba(239,68,68,.15);color:var(--sell);border:1px solid rgba(239,68,68,.35)}}
.action-wait{{background:rgba(245,158,11,.15);color:var(--wait);border:1px solid rgba(245,158,11,.35)}}
.action-avoid{{background:rgba(107,114,128,.15);color:var(--avoid);border:1px solid rgba(107,114,128,.35)}}
.score-bar-wrap{{display:flex;align-items:center;gap:10px}}
.score-bar{{flex:1;height:7px;border-radius:4px;background:rgba(255,255,255,.06);overflow:hidden}}
.score-fill{{height:100%;border-radius:4px;transition:width .4s}}
.score-num{{font-size:.78rem;font-weight:700;color:var(--txt);white-space:nowrap}}
.score-reasons{{list-style:none;display:flex;flex-direction:column;gap:4px}}
.score-reasons li{{font-size:.74rem;color:var(--lbl);padding-left:12px;position:relative}}
.score-reasons li::before{{content:"—";position:absolute;left:0;color:var(--border)}}

/* ── Signals table (LIVE / ARMED / PENDING) ── */
.sig-table td, .sig-table th{{white-space:nowrap}}
.sig-table .sig-note{{white-space:normal;min-width:260px;color:var(--lbl);font-size:.73rem}}
.sig-badge{{font-size:.68rem;font-weight:700;padding:3px 9px;border-radius:10px;text-transform:uppercase;letter-spacing:.4px}}
.sig-live{{background:rgba(16,185,129,.15);color:var(--buy);border:1px solid rgba(16,185,129,.35)}}
.sig-armed{{background:rgba(245,158,11,.18);color:var(--wait);border:1px solid rgba(245,158,11,.4)}}
.sig-pending{{background:rgba(255,255,255,.05);color:var(--lbl);border:1px solid var(--border)}}

/* ── R data cards ── */
.dc-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:14px}}
.dc-card{{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:14px;display:flex;flex-direction:column;gap:8px}}
.dc-hdr{{display:flex;justify-content:space-between;align-items:center}}
.dc-sym{{font-size:1rem;font-weight:700;color:var(--accent)}}
.squeeze-badge{{font-size:.7rem;font-weight:700;color:var(--gold-bright);background:rgba(212,178,90,.12);border:1px solid rgba(212,178,90,.35);padding:2px 8px;border-radius:12px;animation:glow 1.5s infinite alternate}}
@keyframes glow{{from{{box-shadow:0 0 4px rgba(212,178,90,0)}}to{{box-shadow:0 0 10px rgba(212,178,90,.4)}}}}
.dc-row{{display:flex;justify-content:space-between;font-size:.78rem;border-bottom:1px solid rgba(255,255,255,.04);padding-bottom:5px}}
.dc-row:last-child{{border-bottom:none;padding-bottom:0}}
.dc-lbl{{color:var(--lbl);font-size:.73rem;text-transform:uppercase;letter-spacing:.5px;white-space:nowrap;margin-right:8px}}

/* ── Economic events ── */
.econ-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}}
.econ-card{{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:14px;display:flex;flex-direction:column;gap:6px}}
.econ-date{{font-size:.72rem;color:var(--lbl);font-family:monospace}}
.econ-event{{font-size:.83rem;font-weight:600;color:var(--txt)}}
.econ-meta{{display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
.econ-country{{font-size:.72rem;color:var(--lbl)}}
.econ-detail{{font-size:.72rem;color:var(--lbl)}}

/* ── Sector cards ── */
.sector-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}}
.sector-card{{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:12px}}
.sector-name{{font-size:.75rem;color:var(--lbl);margin-bottom:4px}}
.sector-rt{{font-size:1.1rem;font-weight:700}}
.sector-sub{{font-size:.7rem;color:var(--lbl);margin-top:2px}}

/* ── Market news ── */
.mkt-news-item{{font-size:.82rem;color:var(--lbl);padding:5px 0;border-bottom:1px solid var(--border)}}
.mkt-news-item:last-child{{border-bottom:none}}

/* ── Badges ── */
.badge{{font-size:.7rem;padding:2px 8px;border-radius:12px;font-weight:700;text-transform:uppercase;white-space:nowrap}}
.bull{{color:var(--pos)}} .bull.badge{{background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.25)}}
.bear{{color:var(--neg)}} .bear.badge{{background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.25)}}
.neut{{color:var(--neut)}} .neut.badge{{background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.25)}}
.pos{{color:var(--pos)}} .neg{{color:var(--neg)}}

/* ── Raw data (collapsible) ── */
.raw-block{{background:var(--surface2);border:1px solid var(--border);border-radius:8px;margin-bottom:10px;overflow:hidden}}
.raw-block summary{{cursor:pointer;padding:12px 16px;font-size:.85rem;font-weight:600;color:var(--accent);list-style:none;display:flex;align-items:center;gap:8px;user-select:none}}
.raw-block summary::-webkit-details-marker{{display:none}}
.raw-block summary::before{{content:"▶";font-size:.6rem;color:var(--lbl);transition:transform .2s}}
.raw-block[open] summary::before{{transform:rotate(90deg)}}
.raw-block summary:hover{{background:rgba(0,217,255,.04)}}
.raw-inner{{padding:16px}}
.raw-table-wrap{{overflow-x:auto;margin-bottom:14px}}
.raw-table{{width:100%;border-collapse:collapse;font-size:.74rem;white-space:nowrap}}
.raw-table th{{color:var(--lbl);padding:4px 8px;border-bottom:1px solid var(--border);text-align:left;font-weight:500;text-transform:uppercase;font-size:.68rem;letter-spacing:.5px}}
.raw-table td{{padding:4px 8px;border-bottom:1px solid rgba(255,255,255,.03)}}
.raw-tf{{color:var(--accent);font-weight:700;font-family:monospace;width:40px}}
.raw-news-title{{font-size:.72rem;color:var(--lbl);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px}}
.raw-news-item{{font-size:.8rem;padding:6px 0;border-bottom:1px solid rgba(255,255,255,.04);display:flex;align-items:flex-start;gap:8px;flex-wrap:wrap}}
.raw-news-item:last-child{{border-bottom:none}}
.raw-src{{font-size:.72rem;color:var(--lbl)}}
.raw-news{{margin-top:4px}}

/* ── Footer ── */
.footer{{text-align:center;padding:20px;color:var(--lbl);font-size:.75rem}}
.footer .warn{{color:rgba(239,68,68,.6);margin-top:4px}}
</style>
</head>
<body>

<!-- ── HEADER ── -->
<div class="header">
  <div class="header-brand">
    {f'<img class="header-logo" src="{_logo_data_uri()}" alt="{BRAND_NAME}">' if _logo_data_uri() else ""}
    <h1>{BRAND_NAME.split()[0]} <span class="hl">{" ".join(BRAND_NAME.split()[1:])}</span></h1>
  </div>
  <div class="tagline">{BRAND_TAGLINE}</div>
  <div class="meta-row">
    <span>Generated: <strong>{now_str}</strong></span>
    <span>Pairs: <strong>{pairs_analyzed}</strong></span>
    <span>Model: <strong>{model} via {'Claude membership' if provider == 'membership' else 'API credits'}</strong></span>
    <span>Tokens: <strong>{tokens_in:,} in / {tokens_out:,} out</strong></span>
    <span>Data: <strong>{source_label}</strong></span>
  </div>
  <div>
    <div class="status-pill">
      <span class="sdot" style="background:{status_color}"></span>
      <strong style="color:{status_color}">US: {us_status}</strong>
      <span class="sep">·</span>
      <span>{us_note}</span>
      <span class="sep">·</span>
      <span>{fx_note}</span>
      <span class="sep">·</span>
      <span>Sessions: {sessions}</span>
    </div>
  </div>
</div>

<div class="container">

<!-- ── SECTION 0: SIGNAL SCORECARD (deterministic, no AI) ── -->
{"" if not scorecard_cards else f'''
<div class="section">
  <h2>Signal Scorecard</h2>
  <p style="font-size:.8rem;color:var(--lbl);margin-bottom:16px">Deterministic 0-100 score per pair from timeframe alignment, backtested edge, and exhaustion warnings — same inputs always give the same score.</p>
  <div class="score-grid">{scorecard_cards}</div>
</div>
'''}

<!-- ── UPDATE VS PREVIOUS REPORT ── -->
{"" if not updates_html else f'''
<div class="section">
  <h2>Update vs Last Report</h2>
  <p style="font-size:.8rem;color:var(--lbl);margin-bottom:16px">Whether the previous plan is still waiting, in progress, hit, or dead, worked out from the price action since it was written — and whether this report keeps, moves or replaces it.</p>
  {updates_html}
</div>
'''}

<!-- ── LOWER-TIMEFRAME ENTRY SCAN ── -->
{"" if not entry_scan_html else f'''
<div class="section">
  <h2>Lower-Timeframe Entries — Right Now</h2>
  <p style="font-size:.8rem;color:var(--lbl);margin-bottom:16px">Closed trigger candles (Kangaroo Tail / Big Shadow) at 1D/4H/1H zones on the 1H, 15m, 5m and 1m charts. Valid at any time of day. Not backtested — lower timeframes are unproven.</p>
  {entry_scan_html}
</div>
'''}

<!-- ── SIGNALS: entry/exit, LIVE EXECUTION vs ARMED vs PENDING ── -->
{"" if not signals_table else f'''
<div class="section">
  <h2>Signals — Entry / Exit / Status</h2>
  <p style="font-size:.8rem;color:var(--lbl);margin-bottom:16px">LIVE EXECUTION = trigger candle already closed, actionable now. ARMED = price is in the zone, waiting on a trigger candle. PENDING = zone identified, price hasn't reached it yet.</p>
  {signals_table}
</div>
'''}

<!-- ── SECTION 1: AI ANALYSIS (what aligns and why + trade plans) ── -->
<div class="section">
  <h2>What Aligns &amp; Why — Trade Plans</h2>
  <div class="brief-grid">{briefing_cards}</div>
  <div style="margin-top:28px;padding-top:20px;border-top:1px solid var(--border)">
    <h3 style="color:var(--lbl);font-size:.78rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:14px">Full AI Reasoning ({model})</h3>
    <div class="analysis-prose">{analysis_html}</div>
  </div>
</div>

<!-- ── SECTION 2: DATA CARDS ── -->
{"" if not (data_cards or exhaustion_cards) else f'''
<div class="section">
  <h2>R Statistical Data &amp; Exhaustion Detection</h2>
  <div class="dc-grid">{exhaustion_cards}{data_cards}</div>
</div>
'''}

<!-- ── ECONOMIC EVENTS ── -->
{"" if not econ_cards else f'''
<div class="section">
  <h2>High-Impact Economic Events — Next 7 Days</h2>
  <div class="econ-grid">{econ_cards}</div>
</div>
'''}

<!-- ── SECTOR PERFORMANCE ── -->
{"" if not sector_cards else f'''
<div class="section">
  <h2>Sector Performance</h2>
  <div class="sector-grid">{sector_cards}</div>
</div>
'''}

<!-- ── MARKET NEWS ── -->
{"" if not mkt_news_html else f'''
<div class="section">
  <h2>Market News</h2>
  {mkt_news_html}
</div>
'''}

<!-- ── SECTION 3: RAW DATA + SOURCE LINKS ── -->
<div class="section">
  <h2>Raw Data &amp; Source Links</h2>
  <p style="font-size:.8rem;color:var(--lbl);margin-bottom:16px">Click any pair to expand full indicator data and linked news articles.</p>
  {raw_blocks}
  <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--border);font-size:.75rem;color:var(--lbl)">
    <strong style="color:var(--txt)">Data sources:</strong>
    {source_label} · Finnhub · Alpha Vantage · R/TTR/rugarch
  </div>
</div>

</div><!-- /container -->

<div class="footer">
  <div><a href="{BRAND_URL}" target="_blank" rel="noopener">{BRAND_NAME}</a> · Grid Archive Trading Agent · {datetime.now().year}</div>
  <div class="warn">For informational purposes only. Not financial advice. Always manage your risk.</div>
</div>

</body>
</html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

    return path
