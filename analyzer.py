import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import anthropic
import config
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL_FINAL, CLAUDE_CHART_TFS
from datetime import datetime
from market_status import market_status_summary
from strategy_loader import load_strategy

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None

# Hard ceiling on chart images sent with one request.
_MAX_VISION_IMAGES = 12


def _collect_images(chart_images: dict) -> list:
    """Flatten {symbol: {tf: png_bytes}} into [(label, png_bytes), ...], keeping only
    the timeframes in CLAUDE_CHART_TFS (each image costs ~1.5k input tokens)."""
    out = []
    if not chart_images:
        return out
    for sym, tf_map in chart_images.items():
        for tf, img_bytes in (tf_map or {}).items():
            if not img_bytes or tf not in CLAUDE_CHART_TFS or len(out) >= _MAX_VISION_IMAGES:
                continue
            out.append((f"{sym} | {tf.upper()}", img_bytes))
    return out


# ── Claude backends ──────────────────────────────────────────────────────────
# Two ways to reach Claude, chosen at startup (config.AI_MODE):
#   "api"        -> ANTHROPIC_API_KEY, billed to API credits
#   "membership" -> the Claude Code CLI on your logged-in plan
# Both take the model per call, so each step can use the cheapest model that is
# good enough. Each returns (text, model_id, input_tokens, output_tokens).

def _call_api(prompt: str, images: list, model: str, max_out: int) -> tuple:
    if client is None:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    blocks = []
    if images:
        blocks.append({"type": "text", "text": "\n=== LOCAL CHART IMAGES (analyse these directly) ===\n"})
        for label, img_bytes in images:
            b64 = base64.standard_b64encode(img_bytes).decode("ascii")
            blocks.append({"type": "text", "text": f"Chart: {label}"})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
    content = [{"type": "text", "text": prompt}] + blocks if blocks else prompt
    resp = client.messages.create(
        model=model,
        max_tokens=max_out,
        messages=[{"role": "user", "content": content}],
    )
    return resp.content[0].text, model, resp.usage.input_tokens, resp.usage.output_tokens


def claude_cli_available() -> bool:
    return shutil.which("claude") is not None


def _call_cli(prompt: str, images: list, model: str, max_out: int) -> tuple:
    """Run on the user's Claude membership via the Claude Code CLI.

    The CLI has no output-token flag, so max_out is not enforced here; the prompt's
    length limits do that. Charts are written to a temp folder and read with the
    CLI's Read tool.
    """
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("Claude Code CLI not found on PATH (npm i -g @anthropic-ai/claude-code, then `claude` once to log in)")

    # An ANTHROPIC_API_KEY in the environment would make the CLI bill API credits
    # instead of the membership, so it must not reach the child process.
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}

    with tempfile.TemporaryDirectory(prefix="ta_charts_") as tmp:
        # Plain text call: Claude Code's default system prompt, tools and skills add
        # ~13k tokens to every run and count against the plan.
        cmd = [exe, "-p", "--output-format", "json", "--no-session-persistence",
               "--system-prompt", "You are a concise, precise trading analyst.",
               "--disable-slash-commands", "--model", model]
        full_prompt = prompt
        if images:
            lines = []
            for i, (label, img_bytes) in enumerate(images):
                path = os.path.join(tmp, f"chart_{i:02d}.png")
                with open(path, "wb") as f:
                    f.write(img_bytes)
                lines.append(f"  {label}: {path}")
            cmd += ["--tools", "Read", "--allowedTools", "Read", "--add-dir", tmp]
            chart_list = "\n".join(lines)
            full_prompt += ("\n\n=== LOCAL CHART IMAGES ===\n"
                            "Open each of these PNG files with the Read tool and analyse them directly:\n"
                            + chart_list + "\n")
        else:
            cmd += ["--tools", ""]
        proc = subprocess.run(cmd, input=full_prompt, capture_output=True, text=True,
                              encoding="utf-8", env=env, timeout=1800)

    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:400]}")
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        raise RuntimeError(f"claude CLI returned non-JSON: {proc.stdout.strip()[:300]}")
    if out.get("is_error"):
        raise RuntimeError(f"claude CLI error: {str(out.get('result'))[:400]}")
    usage = out.get("usage") or {}
    # The CLI reports the model(s) that actually ran.
    used = ", ".join((out.get("modelUsage") or {}).keys()) or model
    tokens_in = (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                 + usage.get("cache_read_input_tokens", 0))
    return out.get("result", ""), used, tokens_in, usage.get("output_tokens", 0)


def generate(prompt: str, images: list, model: str, max_out: int) -> tuple:
    """One Claude call on whichever backend was chosen at startup.
    Returns (text, backend, model_id, input_tokens, output_tokens)."""
    backend = "membership" if config.AI_MODE == "membership" else "api"
    fn = _call_cli if backend == "membership" else _call_api
    try:
        text, model_id, tin, tout = fn(prompt, images, model, max_out)
    except Exception as e:
        other = "membership" if backend == "api" else "API credits"
        raise RuntimeError(f"Claude call failed on {backend} ({model}): {e}\n"
                           f"  If this is a credits/limit problem, rerun and pick {other}.") from e
    return text, backend, model_id, tin, tout


def prompt_ai_mode() -> str:
    """Ask which Claude backend to use, store it in config.AI_MODE, and return it.

    Non-interactive runs (scheduled task, backend) skip the question and keep
    the AI_MODE from .env.
    """
    default = config.AI_MODE if config.AI_MODE in ("api", "membership") else "api"
    if sys.stdin is None or not sys.stdin.isatty():
        config.AI_MODE = default
        return default
    print(f"  Claude backend (default: {default})")
    print("  Choose:  [1] API credits (ANTHROPIC_API_KEY)   |   [2] Claude membership (Claude Code login)")
    try:
        raw = input("  Backend > ").strip().lower()
    except EOFError:
        raw = ""
    if raw in ("1", "api", "credits"):
        mode = "api"
    elif raw in ("2", "membership", "member", "plan"):
        mode = "membership"
    else:
        mode = default
    if mode == "membership" and not claude_cli_available():
        print("  Claude Code CLI not found -- falling back to API credits.")
        mode = "api"
    config.AI_MODE = mode
    return mode


def _format_exhaustion_tfs(per_timeframe: dict) -> str:
    lines = []
    for tf, r in per_timeframe.items():
        if r.get("signal") not in ("BOTTOM_EXHAUSTION", "TOP_EXHAUSTION"):
            continue
        lines.append(
            f"  {tf} | {r.get('signal')} | RSI={r.get('rsi5')} | "
            f"z={r.get('z_score')} | wick={r.get('lower_wick_ratio')} | "
            f"vol={r.get('vol_spike')} | {r.get('explanation', '')}"
        )
    return "\n".join(lines) if lines else "  (none fired)"


def _format_non_firing_tfs(per_timeframe: dict) -> str:
    lines = []
    for tf, r in per_timeframe.items():
        if r.get("signal") == "NONE":
            lines.append(
                f"  {tf} | RSI={r.get('rsi5')} | z={r.get('z_score')} — no extreme detected"
            )
    return "\n".join(lines) if lines else "  (all timeframes fired)"


def _format_all_exhaustion(exhaustion_data: dict) -> str:
    if not exhaustion_data:
        return "No exhaustion data available."
    blocks = []
    for sym, ed in exhaustion_data.items():
        ptf = ed.get("per_timeframe", {})
        blocks.append(
            f"--- {sym} ---\n"
            f"Confluence Signal : {ed.get('confluence_signal', 'NONE')}\n"
            f"Higher TF Confirms: {ed.get('higher_tf_confirms', False)}\n"
            f"Dominant Condition: {ed.get('dominant_condition', 'N/A')}\n"
            f"Bottom timeframes : {ed.get('bottom_tfs', [])}\n"
            f"Top timeframes    : {ed.get('top_tfs', [])}\n"
            f"Weights           : bottom={ed.get('bottom_weight', 0)}  top={ed.get('top_weight', 0)}\n"
            f"\nPer-Timeframe Breakdown:\n{_format_exhaustion_tfs(ptf)}\n"
            f"\nConfluence Explanation:\n{ed.get('confluence_explanation', 'No exhaustion data available.')}\n"
            f"\nConditions that did NOT fire:\n{_format_non_firing_tfs(ptf)}"
        )
    return (
        "EXHAUSTION DETECTION\n"
        "====================\n"
        + "\n\n".join(blocks)
        + "\n\nInterpretation:\n"
        "- STRONG signal + higher_tf_confirms=True  → weight as potential reversal\n"
        "- STRONG signal + higher_tf_confirms=False → weight as counter-trend bounce only\n"
        "- WEAK signal                              → early warning only, do not trade alone\n"
        "- NONE                                     → no exhaustion, trend continuation likely\n"
    )


def _safe_json(obj) -> str:
    """Serialize but cap total length to avoid token overflow."""
    raw = json.dumps(obj, indent=1, default=str)
    if len(raw) > 120_000:
        raw = raw[:120_000] + "\n... [truncated]"
    return raw


def analyze_all_pairs(tech_summaries: list, sentiments: list, external_data: dict = None, mkt_status: dict = None, exhaustion_data: dict = None, chart_images: dict = None, live_block: str = "", trend_block: str = "", prior_block: str = "") -> dict:
    via = "membership" if config.AI_MODE == "membership" else "API"
    print(f"  Sending {len(tech_summaries)} pairs to Claude {CLAUDE_MODEL_FINAL} ({via}) for the final review...")

    ext         = external_data or {}
    per_symbol  = ext.get("per_symbol", {})
    sent_map    = {s["symbol"]: s for s in sentiments}

    pairs_data = []
    for ts in tech_summaries:
        sym     = ts["symbol"]
        quality = ts.get("data_quality", "full")
        note    = ts.get("data_note", "")
        pairs_data.append({
            "symbol":        sym,
            "current_price": ts.get("current_price"),
            "meta":          ts.get("meta", {}),
            "data_quality":  quality,
            "data_note":     note if note else None,
            "timeframes":    ts.get("timeframes", {}),
            "sentiment":     sent_map.get(sym, {}),
            "analyst":       per_symbol.get(sym, {}).get("recommendation"),
            "earnings_date": per_symbol.get(sym, {}).get("earnings_date"),
            "insider":       per_symbol.get(sym, {}).get("insider_signal"),
            "social":        per_symbol.get(sym, {}).get("social"),
            "av_sentiment":  per_symbol.get(sym, {}).get("av_sentiment"),
            "fh_news":       per_symbol.get(sym, {}).get("news", [])[:3],
        })

    market_ctx = ""
    if ext.get("econ_calendar"):
        events = [f"{e['date']} [{e['impact'].upper()}] {e['country']} {e['event']}" for e in ext["econ_calendar"][:8]]
        market_ctx += "HIGH-IMPACT ECONOMIC EVENTS THIS WEEK:\n" + "\n".join(events) + "\n\n"
    if ext.get("sectors"):
        secs = [f"{k}: {v['realtime']} (1D:{v['1d']})" for k, v in list(ext["sectors"].items())[:8]]
        market_ctx += "SECTOR PERFORMANCE:\n" + "\n".join(secs) + "\n\n"
    if ext.get("market_news"):
        market_ctx += "MARKET NEWS:\n" + "\n".join(f"- {h}" for h in ext["market_news"][:6])

    exhaustion_section = _format_all_exhaustion(exhaustion_data or {})
    status_summary = market_status_summary(mkt_status) if mkt_status else ""
    us_phase       = mkt_status.get("us_equities", {}).get("phase", "closed") if mkt_status else "closed"

    # No session restriction: trades are valid at any hour. Market status below is
    # liquidity/gap context only, never a reason to withhold a setup.
    phase_instruction = (
        f"Trades are valid at ANY time of day -- there is NO session window and no time-of-day gate. "
        f"(US equities status right now: {us_phase}; use that and the active FX sessions only as "
        f"liquidity / spread / gap-risk context, never as a reason to withhold a setup.)\n"
        "For EVERY pair give one clear status:\n"
        "  TRADE NOW -- a closed trigger candle is at a zone, in line with the trend (see the lower-timeframe entry scan)\n"
        "  WAIT FOR TRIGGER -- price is at/near a zone; name the exact candle to wait for and on which timeframe\n"
        "  WAIT FOR PULLBACK -- right direction but overextended; define the pullback level\n"
        "  WAIT FOR EVENT -- needs a catalyst (data release, level break)\n"
        "  STAY AWAY -- no edge, too risky, or conflicting signals\n"
        "Describe where entries exist on the lower timeframes (1H/15m/5m/1m) right now, how fresh they are, "
        "and what would invalidate them."
    )

    strategy_kb = load_strategy()
    strategy_section = f"""
═══════════════════════════════════════════════
GRID ARCHIVE STRATEGY KNOWLEDGE BASE (authoritative IP)
═══════════════════════════════════════════════
This is the user's proprietary Grid Archive method, exported from their knowledge base.
Apply it EXACTLY — it governs every call you make below.

{strategy_kb}
""" if strategy_kb else "(Strategy knowledge base unavailable — apply general professional trading analysis)"

    prompt = f"""You are The Grid Archive Pro-Tier Trading Analyst, applying the proprietary
Grid Archive naked-price-action method below. Today is {datetime.now().strftime('%A, %B %d, %Y %I:%M %p')}.

METHOD PRIORITY (non-negotiable): The Grid Archive is a NAKED PRICE ACTION method.
Structure governs every decision: Architect's Zones ("Beer Bellies"), Order Blocks, the
50% Midpoint, the 88.6% "Golden" Fibonacci coordinate, and the "Bible" trigger candles
(Kangaroo Tail, Big Shadow, Wammie/Moolah). The indicator values in the data (RSI, MACD,
ADX, BB, Stoch) are SECONDARY CONFIRMATION ONLY — never the basis for a call. Honour the
invalidation rules. There is NO session or time-of-day restriction: setups are valid 24 hours a day.
Write with the method's own vocabulary and decisive, rule-based voice per the VOICE AND
STYLE section of the knowledge base.

{strategy_section}

{status_summary}

PHASE INSTRUCTION:
{phase_instruction}

{live_block if live_block else "(No backtested-edge setups active right now.)"}

MACRO & MARKET CONTEXT (Finnhub + Alpha Vantage):
{market_ctx}

RAW MARKET DATA FOR ALL PAIRS IN "LOCKED IN" WATCHLIST
(includes analyst ratings, insider activity, social sentiment, earnings dates)
{_safe_json(pairs_data)}

{exhaustion_section}

{trend_block}

{prior_block}

═══════════════════════════════════════════════
YOUR TASK
═══════════════════════════════════════════════
Analyze ALL pairs using the strategy and data above. Be CONCISE: this is an at-a-glance trade sheet,
not an essay. Use actual numbers, short phrases and fragments, no filler, no restating the method,
no long indicator walk-throughs. Do not repeat the same fact twice. Each pair card is capped at 100
lines; aim for about 25-30.

Output exactly this structure and nothing else:

## MARKET SNAPSHOT
2-3 lines max: macro tone and the one or two things that matter for these pairs.

## RANKING
One line per pair, best to worst:
`#. SYMBOL | Bullish/Bearish/Neutral | STATUS | conviction x/10 | 8-word reason`
STATUS is one of: TRADE NOW / WAIT FOR TRIGGER / WAIT FOR PULLBACK / WAIT FOR EVENT / STAY AWAY.
Bias must follow the COMPUTED TREND BIAS. TRADE NOW requires an A+ or B grade (DECISION FRAMEWORK)
with price AT the level now: either a closed 5m/15m/1H trigger or a limit entry at the level with a
structural stop. ENTRY PRESENT lines in the lower-timeframe entry scan count as a closed trigger.
Respect the late-entry rule: if price is already past the level, use WAIT FOR PULLBACK.

## PAIR CARDS
One card per pair, in ranking order, in this format (drop a line only if it truly does not apply):

### SYMBOL -- Bias · STATUS · Trade type (Scalp/Intraday/Swing) · hold time
- **Last report:** ONLY if a status for this pair is given under PREVIOUS REPORT STATUS: one short line saying
  whether the earlier plan is still valid, in progress, hit, or dead, and whether this report KEEPS, MOVES or REPLACES it.
- **Verdict:** one sentence: what to do and why.
- **Trend:** 1W/1D/4H/1H in one line, e.g. `1D bear (below 50/200) | 4H bear | 1H bounce`.
- **Levels:** key support / resistance / the zone that matters, with prices.
- **Entries now (lower TFs):** one short line per timeframe from the entry scan (1H/15m/5m/1m):
  present / awaiting trigger / none, with levels and how many bars ago. If none, say what candle to wait for and where.
- **Grade:** A+ / B / C (points) with the points that earned it, e.g. `B (2): London-low sweep + closed 15m kangaroo -> half size`.
  Name the setup (Zone-to-Zone, Session Range, 88.6, Midpoint, Last Kiss, ...). If a must-have is missing, say which one.
- **Plan:** Direction | Entry (limit / trigger / retest) | Stop | TP1 / TP2 / TP3 | R:R on TP2 | trigger to confirm.
- **Invalidation:** the level or price action that kills it. If primary fails, the alternate in one line.
- **Size:** risk budget x 1-2% / stop distance = position size, effective leverage (one line, show the math).
  Size by grade: A+ = 1% (2% only for setups tagged OOS:SURVIVED), B = 0.5% (half size), C = no trade.
- **Risks:** at most 2 short bullets (news, correlation, exhaustion).

Pairs with STAY AWAY get a 3-line card: verdict, why, what would change it.

## PLAN_DATA
A single fenced json block, one object per pair, for the PRIMARY plan only (machine-read next run to
track whether it triggered, hit targets, or was stopped). Numbers only, no text in the number fields;
use null for dir and all levels when the status is STAY AWAY or there is no entry:
```json
[{{"symbol":"XAUUSD","dir":"short","entry":3962.0,"stop":3978.0,"tp1":3938.0,"tp2":3901.0,"tp3":3871.0,"status":"WAIT FOR TRIGGER"}}]
```

No other sections. No source lists, no per-timeframe essays, no closing summary.
Use actual numbers from the data. This will be used to place real trades.
"""

    # Output cap scales with the pair count: a compact card is ~700-1200 tokens.
    max_out = min(8192, 1500 + 1200 * len(pairs_data))
    images = _collect_images(chart_images)
    if images:
        print(f"  Attaching {len(images)} local chart images...")

    text, backend, model_id, tokens_in, tokens_out = generate(prompt, images, CLAUDE_MODEL_FINAL, max_out)

    return {
        "analysis":       text,
        "timestamp":      datetime.now().isoformat(),
        "pairs_analyzed": len(pairs_data),
        "model":          model_id,
        "provider":       backend,
        "input_tokens":   tokens_in,
        "output_tokens":  tokens_out,
    }
