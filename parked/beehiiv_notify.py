"""
Beehiiv newsletter drafts (Phase: notifications).

Best-effort, deterministic (no AI call) -- mirrors telegram_notify.py. When
the pipeline finds pair(s) scoring >= config.SIGNAL_ALERT_SCORE_THRESHOLD,
build a branded HTML summary and create it as a DRAFT post in Beehiiv
(status="draft" -- NEVER auto-published; review + hit publish yourself in
Beehiiv's UI). At most one draft per calendar day so reruns don't clutter
your drafts list.

NOTE: written against Beehiiv's v2 "Create Post" API as documented at
https://developers.beehiiv.com at the time this was built. Beehiiv's schema
has changed before -- if publish_draft/create_draft_post starts failing,
_build_payload() is the one place to adjust the JSON shape once you have a
live BEEHIIV_API_KEY/BEEHIIV_PUBLICATION_ID to test against.
"""
import os
from datetime import datetime

import requests

from config import (
    BEEHIIV_API_KEY, BEEHIIV_PUBLICATION_ID, SIGNAL_ALERT_SCORE_THRESHOLD, BASE_DIR,
)
from report_generator import BRAND_NAME, BRAND_URL

_API_URL    = "https://api.beehiiv.com/v2/publications/{pub_id}/posts"
_DRAFT_MARK = os.path.join(BASE_DIR, "logs", "beehiiv_draft_dates.txt")


def _already_drafted_today() -> bool:
    today = datetime.now().strftime("%Y-%m-%d")
    if not os.path.exists(_DRAFT_MARK):
        return False
    with open(_DRAFT_MARK, encoding="utf-8") as f:
        return today in {line.strip() for line in f}


def _mark_drafted_today():
    os.makedirs(os.path.dirname(_DRAFT_MARK), exist_ok=True)
    with open(_DRAFT_MARK, "a", encoding="utf-8") as f:
        f.write(datetime.now().strftime("%Y-%m-%d") + "\n")


def _build_html(qualifying: list, live_setups: list) -> str:
    from telegram_notify import _best_setup_for  # reuse the same setup-matching logic
    rows = ""
    for s in sorted(qualifying, key=lambda x: -x["score"]):
        direction = "LONG" if s["direction"] == "long" else "SHORT"
        color = "#1DB954" if s["direction"] == "long" else "#ef4444"
        setup = _best_setup_for(s["symbol"], live_setups)
        detail = ""
        if setup:
            st = setup.get("stats") or {}
            if st.get("oos_survivor"):
                edge = f"OOS survived, exp {st['expectancy_r']:+.2f}R"
            elif st.get("oos_tested"):
                edge = "OOS failed -- curve-fit risk"
            else:
                edge = "unproven / no sample"
            tgt = setup.get("zone_to_zone_target")
            detail = (
                f"<p style='margin:4px 0;color:#555'>Setup: {setup['setup']} "
                f"({setup['tf'].upper()}) &mdash; {edge}<br>"
                f"Entry {setup['entry']:.6g} | Stop {setup['stop']:.6g}"
                + (f" | Target {tgt:.6g}" if tgt is not None else "") + "</p>"
            )
        rows += (
            f"<h3 style='margin:18px 0 2px'>{s['symbol']} "
            f"<span style='color:{color}'>{direction}</span> "
            f"<span style='color:#888;font-weight:normal'>&middot; Score {s['score']}/100 "
            f"({s['label']})</span></h3>" + detail
        )
    today_str = datetime.now().strftime("%A, %B %d, %Y")
    return (
        f"<h2>{BRAND_NAME} &mdash; High-Probability Setups, {today_str}</h2>"
        f"<p>Today's Grid Archive scan flagged the setups below as high-conviction "
        f"(deterministic score &ge; {SIGNAL_ALERT_SCORE_THRESHOLD}/100).</p>"
        f"{rows}"
        f"<p style='margin-top:24px;font-size:.85em;color:#888'>Not financial advice. "
        f"Always manage your risk. &mdash; <a href='{BRAND_URL}'>{BRAND_URL}</a></p>"
    )


def _build_payload(subject: str, html: str) -> dict:
    """Isolated so the JSON shape is a one-spot fix if Beehiiv's schema
    differs from what's implemented here."""
    return {
        "title": subject,
        "status": "draft",
        "content_tags": ["grid-archive", "signal-alert"],
        "content": {"free": {"web": html, "email": html}},
    }


def create_draft_post(subject: str, html: str):
    """POST a draft post to Beehiiv. Returns the parsed response dict on
    success, or None on any failure (never raises)."""
    if not BEEHIIV_API_KEY or not BEEHIIV_PUBLICATION_ID:
        return None
    try:
        resp = requests.post(
            _API_URL.format(pub_id=BEEHIIV_PUBLICATION_ID),
            headers={"Authorization": f"Bearer {BEEHIIV_API_KEY}",
                     "Content-Type": "application/json"},
            json=_build_payload(subject, html),
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  Beehiiv draft failed: {e}")
        return None


def draft_high_probability_newsletter(signal_scores: dict, live_setups: list = None) -> bool:
    """Best-effort: if any pair scores >= the configured threshold today and
    no draft has been created yet today, POST one consolidated DRAFT post to
    Beehiiv. Never raises. Returns True if a draft was created."""
    if not BEEHIIV_API_KEY or not BEEHIIV_PUBLICATION_ID:
        return False
    try:
        qualifying = [
            s for s in (signal_scores or {}).values()
            if s.get("score", 0) >= SIGNAL_ALERT_SCORE_THRESHOLD
            and s.get("direction") in ("long", "short")
        ]
        if not qualifying or _already_drafted_today():
            return False
        subject = (f"{BRAND_NAME}: {len(qualifying)} high-probability setup(s) "
                   f"-- {datetime.now().strftime('%b %d')}")
        html = _build_html(qualifying, live_setups)
        result = create_draft_post(subject, html)
        if result is None:
            return False
        _mark_drafted_today()
        print(f"  Beehiiv: drafted newsletter for {len(qualifying)} pair(s)")
        return True
    except Exception as e:
        print(f"  Beehiiv notify failed: {e}")
        return False
