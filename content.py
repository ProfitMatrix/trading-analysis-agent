"""
Daily content kit: short-video scripts and captions from the latest report.

Two modes:
  bias   (default) before the move: the bias, the level, what would flip it.
  recap  after the move: what price did vs the report's call, using fresh MT5 data
         and the same plan tracker the daily report uses (no guessing).

Every number comes from the report snapshot or MT5. Written in the Big Gee voice
(anti-hype, proof over promises) and ends with the subscription call to action.

    python content.py                  # bias kit from the latest report
    python content.py recap            # recap kit: what happened since that report
    python content.py recap --my-trades   # also include YOUR real MT5 results (wins AND losses)

Output: reports/content_<mode>_<time>.md (plain text, easy to copy to your phone).
"""
import glob
import json
import os
import sys
from datetime import datetime

import config
from config import REPORTS_DIR

CONTENT_MODEL = os.environ.get("CONTENT_MODEL", "claude-sonnet-5-5")
CTA = os.environ.get(
    "CONTENT_CTA",
    "My full daily rundown and signals are in The Kitchen. Link in bio. Pull up a chair.")

VOICE = """VOICE (Big Gee, @lifewithbiggee, trading storefront "Gee The Profit", community "The Kitchen"):
- Direct, warm, Southern, grounded. Short declarative sentences. Talks like someone who has done the work.
- Cooking metaphors for discipline when natural: low & slow, let it rest, don't rush the heat.
- Confident without bragging. Proof over promises. Tagline: "Low & Slow."
- NEVER: guarantees, "easy money", fake urgency or scarcity, "DM me to change your life", profit promises,
  hype emoji (🚀💰💎🤑). Emoji sparingly and only from: 📈 🍳 🎥 🔥 🌊."""

RULES = """HARD RULES:
- Use ONLY numbers that appear in the data below. Never invent a level, a result or a percentage.
- Prices are the broker's (MT5) prices; say "on my broker's feed" if a number could be compared to another chart.
- Never claim a win that the data doesn't show. If the call failed or hasn't triggered, say so straight.
  Owning a miss builds more trust than a highlight reel.
- If the trader's own trades are included, report them exactly, losses included, never only the winners.
- Include the line "Not financial advice. Trade your own plan." once, in the caption.
- End every script with the call to action, in your own words but keeping its meaning: {cta}"""


def _latest_snapshot() -> dict:
    paths = sorted(glob.glob(os.path.join(REPORTS_DIR, "snapshots", "*.json")), key=os.path.getmtime)
    if not paths:
        raise SystemExit("No report snapshot yet. Run the daily report first.")
    return json.load(open(paths[-1], encoding="utf-8"))


def _recap_data(snap: dict) -> dict:
    """Fresh MT5 data + the plan tracker's verdict on the snapshot's plans."""
    from market_data import build_summary
    from mt5_data import get_market_data
    from plan_tracker import prior_status
    from trend_bias import trend_bias_all

    raw = {s: get_market_data(s) for s in snap["symbols"]}
    summaries = [build_summary(s, r) for s, r in raw.items()]
    trends = trend_bias_all(raw)
    statuses = prior_status(snap, raw, summaries, trends)
    out = {}
    for s in snap["symbols"]:
        p0 = (snap.get("per_symbol") or {}).get(s, {}).get("price")
        p1 = raw[s].get("current_price")
        st = statuses.get(s, {})
        out[s] = {"price_at_report": p0, "price_now": p1,
                  "move_points": round(p1 - p0, 2) if (p0 and p1) else None,
                  "move_pct": round((p1 - p0) / p0 * 100, 2) if (p0 and p1) else None,
                  "plan": st.get("plan"), "plan_outcome": st.get("label"),
                  "hours_since_report": st.get("hours"),
                  "trend_now": (trends.get(s) or {}).get("label")}
    return out


def build_prompt(mode: str, snap: dict, recap: dict | None, trades: dict | None) -> str:
    task = {
        "bias": """Make a BIAS kit (posted before or early in the move): what the bias is, why in one line,
the exact level being watched, what confirms it, and what would prove it wrong.""",
        "recap": """Make a RECAP kit (posted after the move): what the report called, what price actually did
(use the move and the plan tracker's outcome exactly), what that teaches, and what's next.""",
    }[mode]
    parts = [
        "You write short-form trading content for a trader's own channels.",
        VOICE, RULES.format(cta=CTA), "TASK: " + task,
        f"REPORT ({snap.get('created')}), the trader's own analysis:\n{snap.get('plan', '')}",
        "REPORT PLANS (machine-readable):\n" + json.dumps(snap.get("plans"), indent=1),
    ]
    if recap:
        parts.append("WHAT HAPPENED SINCE THE REPORT (MT5 + plan tracker):\n" + json.dumps(recap, indent=1, default=str))
    if trades:
        parts.append("THE TRADER'S OWN CLOSED TRADES, LAST 24H (real MT5 results):\n" + json.dumps(trades, indent=1, default=str))
    parts.append("""OUTPUT (markdown, exactly these sections):

## 30-second script
Lines tagged [HOOK 0-3s], [BIAS], [THE LEVEL], [WHAT FLIPS IT] (or for recap: [HOOK], [THE CALL], [WHAT HAPPENED],
[THE LESSON], [NEXT]), then [CTA]. About 75-90 spoken words. Spoken English, not report-speak.

## 60-second script
Same structure with one more beat of reasoning. About 150-170 words.

## On-screen text
4-6 short overlays (max 6 words each) in order.

## Caption
2-4 short lines + the "Not financial advice" line + 5-8 relevant hashtags (no hype tags).

## X / Threads post
Under 270 characters.

## Three hook options
Alternative first lines to A/B test.""")
    return "\n\n".join(parts)


def run(mode: str = "bias", my_trades: bool = False) -> str:
    from analyzer import generate

    snap = _latest_snapshot()
    recap = _recap_data(snap) if mode == "recap" else None
    trades = None
    if my_trades:
        from positions import account_snapshot
        acc = account_snapshot(snap["symbols"])
        trades = {s: v["closed"] for s, v in (acc.get("per_symbol") or {}).items() if v["closed"]}
    print(f"  {mode} kit from report {snap.get('created')} ({', '.join(snap['symbols'])})")
    text, backend, model_id, _, _ = generate(build_prompt(mode, snap, recap, trades), [], CONTENT_MODEL, 3000)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    out = os.path.join(REPORTS_DIR, f"content_{mode}_{datetime.now():%Y%m%d_%H%M%S}.md")
    header = f"# Content kit: {mode} · report {snap.get('created')} · {model_id} via {backend}\n\n"
    with open(out, "w", encoding="utf-8") as f:
        f.write(header + text)
    return out


if __name__ == "__main__":
    from analyzer import prompt_ai_mode
    prompt_ai_mode()
    args = sys.argv[1:]
    m = "recap" if "recap" in args else "bias"
    path = run(m, my_trades="--my-trades" in args)
    print(f"Saved: {path}")
    with open(path, encoding="utf-8") as f:
        print(f.read())
