"""
Previous-report tracking.

Every report ends with a machine-readable PLAN_DATA block (entry/stop/targets per
pair). On the next run this replays the price action since that report and says,
by rule rather than opinion, whether the old plan is still waiting, in progress,
hit its targets, got stopped, or went stale -- then compares it with the new plan
(unchanged / repositioned / flipped / new signal). No model call, no extra data.
"""
import json
import re
from datetime import datetime

import numpy as np
import pandas as pd

MAX_PLAN_AGE_H = 48          # an untriggered plan older than this is stale
SAME_LEVEL_ATR = 0.5         # levels within this many ATRs count as "unchanged"
_PRICE_TFS     = ("5m", "15m", "1h")   # finest first: used to replay what price did
_FENCE = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.S)


# ── Parsing the model's PLAN_DATA block ──────────────────────────────────────

def _num(v):
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def parse_plans(text: str) -> tuple[str, list]:
    """Split the PLAN_DATA block off the analysis. Returns (clean_text, plans)."""
    m = None
    for m in _FENCE.finditer(text):
        pass                                   # take the last fenced array
    if not m:
        return text, []
    try:
        raw = json.loads(m.group(1))
    except ValueError:
        return text, []
    plans = []
    for p in raw if isinstance(raw, list) else []:
        if not isinstance(p, dict) or not p.get("symbol"):
            continue
        d = str(p.get("dir") or "").lower()
        d = d if d in ("long", "short") else None
        plan = {"symbol": str(p["symbol"]).upper(), "dir": d, "status": str(p.get("status") or ""),
                **{k: _num(p.get(k)) for k in ("entry", "stop", "tp1", "tp2", "tp3")}}
        if d and (plan["entry"] is None or plan["stop"] is None):
            plan["dir"] = None                 # unusable without entry + stop
        plans.append(plan)
    clean = text[:text.rfind("## PLAN_DATA")] if "## PLAN_DATA" in text else text[:m.start()]
    return clean.rstrip() + "\n", plans


# ── Replaying price since the prior report ───────────────────────────────────

def _bars_since(raw: dict, since: datetime):
    """(high, low, close, index) arrays of bars after `since`, from the finest timeframe available."""
    ts = pd.Timestamp(since.astimezone()).tz_convert("UTC")
    for tf in _PRICE_TFS:
        df = raw.get(tf)
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        if df.index.tz is None:
            # MT5 bars are naive broker server time; shift to UTC before comparing.
            off = int(df.attrs.get("server_utc_offset_h", 0) or 0)
            idx = (df.index - pd.Timedelta(hours=off)).tz_localize("UTC")
        else:
            idx = df.index.tz_convert("UTC")
        mask = np.asarray(idx > ts)
        if mask.any():
            sub = df[mask]
            return sub["High"].to_numpy(float), sub["Low"].to_numpy(float), idx[mask], tf
    return None


def _track(plan: dict, p0, bars, price: float, hours: float, trend: dict | None) -> dict:
    d, entry, stop = plan["dir"], plan["entry"], plan["stop"]
    tps = [plan.get(k) for k in ("tp1", "tp2", "tp3")]
    long = d == "long"
    risk = abs(entry - stop)
    hi, lo, idx, _ = bars

    state, best_tp, entered_at = "waiting", 0, None
    side = 1 if (p0 is None or entry > p0) else -1      # does price have to rise or fall to reach entry?
    for k in range(len(hi)):
        if state == "waiting":
            if (hi[k] >= entry) if side > 0 else (lo[k] <= entry):
                state, entered_at = "open", idx[k]
            elif (lo[k] <= stop) if long else (hi[k] >= stop):
                state = "invalidated"
                break
        if state == "open":
            if (lo[k] <= stop) if long else (hi[k] >= stop):
                state = "stopped"                        # conservative: stop wins a same-bar tie
                break
            for n, tp in enumerate(tps, 1):
                if tp is not None and ((hi[k] >= tp) if long else (lo[k] <= tp)):
                    best_tp = max(best_tp, n)
            if tps[2] is not None and best_tp == 3:
                state = "tp3"
                break

    r_now = ((price - entry) if long else (entry - price)) / risk if risk > 0 else None
    out = {"state": state, "best_tp": best_tp, "r_now": None if r_now is None else round(r_now, 2),
           "entered_at": None if entered_at is None else entered_at.isoformat()}

    if state == "waiting":
        opposed = trend and trend.get("available") and trend["score"] * (1 if long else -1) <= -25
        if hours > MAX_PLAN_AGE_H:
            out["state"], out["label"] = "stale", f"STALE - never triggered in {hours:.0f}h"
        elif opposed:
            out["state"], out["label"] = "weakened", f"WEAKENED - trend bias now {trend['label']}, against the {d}"
        else:
            out["label"] = f"WAITING FOR ENTRY - {abs(price - entry):.6g} away"
    elif state == "open":
        tp_note = f", TP{best_tp} hit" if best_tp else ""
        out["label"] = f"IN PROGRESS - entered{tp_note}, now {r_now:+.1f}R" if r_now is not None else "IN PROGRESS"
    elif state == "tp3":
        out["label"] = "ALL TARGETS HIT"
    elif state == "stopped":
        out["label"] = f"STOPPED OUT{f' after TP{best_tp}' if best_tp else ''}"
    else:
        out["label"] = "INVALIDATED - stop level traded before entry"
    return out


def prior_status(prior: dict | None, raw_data_map: dict, tech_summaries: list, trends: dict | None = None) -> dict:
    """{symbol: {label, state, plan, ...}} for the previous report's plans. {} if no usable prior."""
    if not prior or not prior.get("plans"):
        return {}
    try:
        since = datetime.fromisoformat(prior["timestamp"])
    except (KeyError, ValueError):
        return {}
    hours = (datetime.now().astimezone() - since.astimezone()).total_seconds() / 3600
    price_now = {t["symbol"]: t.get("current_price") for t in tech_summaries}
    out = {}
    for plan in prior["plans"]:
        sym = plan["symbol"]
        if sym not in price_now:
            continue
        base = {"plan": plan, "hours": round(hours, 1), "created": prior.get("created")}
        if not plan.get("dir"):
            out[sym] = {**base, "state": "none", "label": f"NO TRADE LAST TIME ({plan.get('status') or 'stay away'})"}
            continue
        bars = _bars_since(raw_data_map.get(sym, {}), since)
        price = price_now[sym]
        if bars is None or price is None:
            label = "TOO RECENT TO JUDGE - no new bars yet" if hours < 1 else "NO PRICE DATA SINCE LAST REPORT"
            out[sym] = {**base, "state": "unknown", "label": label}
            continue
        p0 = ((prior.get("per_symbol") or {}).get(sym) or {}).get("price")
        out[sym] = {**base, **_track(plan, p0, bars, float(price), hours, (trends or {}).get(sym))}
    return out


def format_prior_block(statuses: dict) -> str:
    if not statuses:
        return ""
    first = next(iter(statuses.values()))
    lines = [f"PREVIOUS REPORT STATUS (report from {first['created']}, {first['hours']}h ago; "
             "computed from the price action since, not opinion)",
             "=" * 70]
    for sym, st in statuses.items():
        p = st["plan"]
        levels = ""
        if p.get("dir"):
            tps = " / ".join(f"{p[k]:.6g}" for k in ("tp1", "tp2", "tp3") if p.get(k) is not None)
            levels = f" | was {p['dir'].upper()} entry {p['entry']:.6g} stop {p['stop']:.6g} targets {tps}"
        lines.append(f"- {sym}: {st['label']}{levels}")
    lines += [
        "",
        "How to use this:",
        "- IN PROGRESS: the trade is live. Manage it (stop to breakeven, trail, partial/exit rules) and do NOT",
        "  issue a fresh entry on top of it unless it is a clearly separate setup.",
        "- WAITING FOR ENTRY: keep the plan if it is still valid; otherwise say what changed and give the new levels.",
        "- WEAKENED / STALE / INVALIDATED / STOPPED OUT / ALL TARGETS HIT: that plan is finished; build a fresh one.",
        "- Always say, in the 'Last report' line, whether this report KEEPS, MOVES or REPLACES the earlier plan.",
    ]
    return "\n".join(lines)


# ── Old plan vs new plan ─────────────────────────────────────────────────────

def compare_plans(new_plans: list, statuses: dict, tech_summaries: list) -> list:
    """One row per pair in the new report: what changed versus the previous report."""
    atr = {t["symbol"]: ((t.get("timeframes", {}).get("1h") or {}).get("atr")
                         or (t.get("current_price") or 0) * 0.003) for t in tech_summaries}
    rows = []
    for new in new_plans:
        sym = new["symbol"]
        st = statuses.get(sym)
        prior_label = st["label"] if st else None
        old = st["plan"] if st else None
        tol = SAME_LEVEL_ATR * (atr.get(sym) or 0)

        if not new["dir"]:
            label, note = "NO SIGNAL", new["status"] or "stay away"
        elif not old or not old.get("dir"):
            label, note = "NEW SIGNAL", f"{new['dir'].upper()} entry {new['entry']:.6g}"
        else:
            state = st["state"]
            same_dir = old["dir"] == new["dir"]
            moved = (abs(old["entry"] - new["entry"]) > tol or abs(old["stop"] - new["stop"]) > tol)
            if state == "open":
                if not same_dir:
                    label, note = "REVERSAL", "open trade is against the new read - exit/reposition"
                elif moved:
                    label, note = "IN PROGRESS - UPDATED LEVELS", f"stop {old['stop']:.6g} -> {new['stop']:.6g}"
                else:
                    label, note = "IN PROGRESS", "plan unchanged"
            elif state == "waiting":
                if not same_dir:
                    label, note = "FLIPPED", f"was {old['dir'].upper()}, now {new['dir'].upper()}"
                elif moved:
                    label, note = "REPOSITIONED", f"entry {old['entry']:.6g} -> {new['entry']:.6g}, stop {old['stop']:.6g} -> {new['stop']:.6g}"
                else:
                    label, note = "STILL VALID", "same entry and stop"
            else:   # weakened / stale / invalidated / stopped / tp3 / unknown
                label, note = "NEW SIGNAL", f"replaces the earlier plan ({st['label'].lower()})"
        rows.append({"symbol": sym, "label": label, "note": note, "prior": prior_label, "new": new})
    return rows
