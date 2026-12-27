"""Step 3b: vision tagging of signal groups that have chart photos, via the Message Batches API.

    python kb/vision_tag.py submit --n 50 --cap 18     # newest N untagged photo groups, refuses if over cap
    python kb/vision_tag.py collect                    # poll open batches, append results, update cost

State (all in kb/):
    vision_results.jsonl   one line per tagged group (append-only; never re-billed)
    vision_batches.json    submitted batch ids + which groups they hold
    vision_cost.json       actual spend from returned usage
Images and message text are sent to the Anthropic API. Nothing else leaves the machine.
"""
import argparse, base64, json, os, sys, time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import anthropic
import yaml
from dotenv import load_dotenv
from PIL import Image
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

KB = Path(__file__).resolve().parent
ROOT = KB.parent
load_dotenv(ROOT / ".env")

MODEL = "claude-opus-5-5"
EFFORT = "medium"
PRICE_IN, PRICE_OUT = 4.00, 20.00           # $/MTok, Opus 5.5 standard
BATCH_DISCOUNT = 0.5
MAX_IMAGES = 4
MAX_SIDE = 1280
EST_PER_GROUP = 0.03                         # pre-pilot guess ($, batch price); replaced by measured average

RESULTS = KB / "vision_results.jsonl"
BATCHES = KB / "vision_batches.json"
COST = KB / "vision_cost.json"
NY = ZoneInfo("America/New_York")

tax = yaml.safe_load(open(KB / "taxonomy.yaml", encoding="utf-8"))

SCHEMA = {
    "type": "object",
    "properties": {
        "images": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "message_id": {"type": "integer"},
                "kind": {"type": "string", "enum": ["price_chart", "pnl_or_result_screenshot", "other"]},
                "symbol_on_chart": {"type": ["string", "null"]},
                "timeframe_on_chart": {"type": "string", "enum": tax["timeframe"]},
                "what_it_shows": {"type": "string"},
            },
            "required": ["message_id", "kind", "symbol_on_chart", "timeframe_on_chart", "what_it_shows"],
            "additionalProperties": False}},
        "pair": {"type": ["string", "null"]},
        "direction": {"type": ["string", "null"], "enum": ["buy", "sell", None]},
        "timeframe": {"type": "string", "enum": tax["timeframe"]},
        "setup_type": {"type": "string", "enum": tax["setup_type"]},
        "concept": {"type": "array", "items": {"type": "string", "enum": tax["concept"]}},
        "entry_on_chart": {"type": ["number", "null"]},
        "stop_on_chart": {"type": ["number", "null"]},
        "targets_on_chart": {"type": "array", "items": {"type": "number"}},
        "evidence": {"type": "string"},
        "confidence": {"type": "integer", "enum": [1, 2, 3]},
        "notes": {"type": "string"},
    },
    "required": ["images", "pair", "direction", "timeframe", "setup_type", "concept", "entry_on_chart",
                 "stop_on_chart", "targets_on_chart", "evidence", "confidence", "notes"],
    "additionalProperties": False,
}

SYSTEM = f"""You tag trade signals from a Telegram signal channel ("Flip King") for a trading research knowledge base.
Each request is ONE trade idea: the call message, its follow-ups, and the screenshots posted with them.
The channel never names its setups, so you infer them from the charts plus the wording.

For every image, first say what it is: a price chart, a P&L/result screenshot (broker app, pips, balance), or other.
Only price charts count as evidence for setup/concept/timeframe. Read the symbol and timeframe printed on the
chart if visible (TradingView/MT4/MT5 show them top-left).

On price charts look for: sweeps/grabs of prior highs or lows (liquidity_sweep), order blocks (last opposite candle
before an impulsive move, often a drawn box), fair value gaps (3-candle imbalance, often a shaded box), break of
structure (bos, continuation break of a swing point) vs change of character (choch, first break against the trend),
supply/demand zones, horizontal support/resistance, trendlines, double tops/bottoms. Note where the drawn entry,
stop and targets (position tool, horizontal lines, labels) sit relative to that structure.

setup_type: reversal (fading a move after a sweep/choch/double top etc.), continuation (with trend after a pullback/bos),
breakout (entering on a break of a level/range), range (trading between range bounds), unclear (cannot tell).
concept: zero or more of {tax["concept"]}. Use "other" for a real structure not in the list and name it in notes
(e.g. head and shoulders, wedge, moving average).

Rules:
- Never force a label. If the chart does not show it, use unclear / unknown / [] / null.
- entry_on_chart / stop_on_chart / targets_on_chart only if you can actually read the price from the chart; else null / [].
- pair/direction: from chart or text; null if neither shows it.
- evidence: ONE short sentence on why you chose the setup and concept, citing what you saw
  (e.g. "15m chart: sweep of Asia low then bullish BOS; entry at OB retest").
- confidence: 3 = chart and text clearly agree; 2 = reasonable read; 1 = guess or no usable price chart.
- Do not judge whether the trade won; outcomes are handled elsewhere."""


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def done_ids():
    ids = {r["signal_id"] for r in load_jsonl(RESULTS)}
    if BATCHES.exists():
        for b in json.load(open(BATCHES)):
            if not b.get("collected"):
                ids |= set(b["signal_ids"])
    return ids


def pick_images(g):
    # call/before-call photos first, then the rest in time order (earliest after-call photo is usually the setup chart)
    msgs = [m for m in g["messages"] if m["photo"]]
    msgs.sort(key=lambda m: (0 if m["role"] == "call" or m["link"] == "lone_photo_before_call" else 1, m["datetime"]))  # setup charts first, then in time order
    return [m["id"] for m in msgs[:MAX_IMAGES]]


def img_block(path):
    im = Image.open(ROOT / path)
    im = im.convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def build_request(g, rule):
    keep = set(pick_images(g))
    ny = datetime.fromisoformat(g["datetime"]).astimezone(NY)
    content = [{"type": "text", "text":
                f"Signal {g['group_id']} | posted {ny:%Y-%m-%d %H:%M} New York time\n"
                f"Parsed from text (may be wrong): pair={g['pair']} direction={g['direction']} "
                f"entry={rule['entry']} stop={rule['stop']} targets={rule['targets']}\n"
                f"Messages in order (role: call / followup / photo):"}]
    for m in g["messages"]:
        line = f"[msg {m['id']} | {m['role']} | {datetime.fromisoformat(m['datetime']).astimezone(NY):%m-%d %H:%M}] {m['text'] or '(no text)'}"
        if m["photo"]:
            line += " [has image]" if m["id"] in keep else " [image not sent]"
        content.append({"type": "text", "text": line})
        if m["photo"] and m["id"] in keep:
            content.append({"type": "text", "text": f"Image from msg {m['id']}:"})
            content.append(img_block("telegram/" + m["photo"]))
    content.append({"type": "text", "text": "Tag this signal."})
    return Request(custom_id=g["group_id"], params=MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=8000, system=SYSTEM,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": content}]))


def cost_state():
    return json.load(open(COST)) if COST.exists() else {"spent_usd": 0.0, "groups": 0, "input_tokens": 0, "output_tokens": 0}


def submit(n, cap):
    groups = load_jsonl(KB / "signal_groups.jsonl")
    rules = {r["signal_id"]: r for r in load_jsonl(KB / "rules_tagged.jsonl")}
    skip = done_ids()
    todo = [g for g in groups if g["photos"] and g["group_id"] not in skip]
    todo.sort(key=lambda g: g["datetime"], reverse=True)          # newest first
    todo = todo[:n]
    cs = cost_state()
    per = cs["spent_usd"] / cs["groups"] if cs["groups"] else EST_PER_GROUP
    est = per * len(todo)
    print(f"submitting {len(todo)} groups ({todo[-1]['datetime'][:10]} .. {todo[0]['datetime'][:10]}), "
          f"est ${est:.2f} at ${per:.4f}/group; spent so far ${cs['spent_usd']:.2f}; cap ${cap:.2f}")
    if cs["spent_usd"] + est * 1.3 > cap:          # 30% margin on the estimate
        sys.exit("refusing: estimate (+30% margin) would exceed cap")
    reqs = [build_request(g, rules[g["group_id"]]) for g in todo]
    client = anthropic.Anthropic()
    b = client.messages.batches.create(requests=reqs)
    log = json.load(open(BATCHES)) if BATCHES.exists() else []
    log.append({"batch_id": b.id, "submitted": datetime.now().isoformat(timespec="seconds"),
                "signal_ids": [g["group_id"] for g in todo], "collected": False})
    json.dump(log, open(BATCHES, "w"), indent=1)
    print("batch", b.id, b.processing_status)


def collect(poll=60):
    client = anthropic.Anthropic()
    log = json.load(open(BATCHES))
    for entry in log:
        if entry["collected"]:
            continue
        while True:
            b = client.messages.batches.retrieve(entry["batch_id"])
            if b.processing_status == "ended":
                break
            print(f"{entry['batch_id']}: {b.processing_status} {b.request_counts}", flush=True)
            time.sleep(poll)
        cs = cost_state()
        ok = bad = 0
        with open(RESULTS, "a", encoding="utf-8") as f:
            for res in client.messages.batches.results(entry["batch_id"]):
                if res.result.type != "succeeded":
                    print("not succeeded:", res.custom_id, res.result.type, flush=True)
                    bad += 1
                    continue
                msg = res.result.message
                u = msg.usage
                tin = u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
                cs["input_tokens"] += tin
                cs["output_tokens"] += u.output_tokens
                cs["spent_usd"] += (tin * PRICE_IN + u.output_tokens * PRICE_OUT) / 1e6 * BATCH_DISCOUNT
                cs["groups"] += 1
                if msg.stop_reason in ("refusal", "max_tokens"):
                    print("stop_reason", msg.stop_reason, res.custom_id, flush=True)
                    bad += 1
                    continue
                text = next(bl.text for bl in msg.content if bl.type == "text")
                data = json.loads(text)
                data.update({"signal_id": res.custom_id, "model": MODEL, "effort": EFFORT,
                             "usage": {"in": tin, "out": u.output_tokens}})
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
                ok += 1
        entry["collected"] = True
        json.dump(log, open(BATCHES, "w"), indent=1)
        json.dump(cs, open(COST, "w"), indent=1)
        print(f"collected {entry['batch_id']}: ok={ok} failed={bad} | total spent ${cs['spent_usd']:.2f} "
              f"over {cs['groups']} groups (${cs['spent_usd']/max(cs['groups'],1):.4f}/group)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("submit"); s.add_argument("--n", type=int, default=50); s.add_argument("--cap", type=float, required=True)
    sp.add_parser("collect")
    a = ap.parse_args()
    submit(a.n, a.cap) if a.cmd == "submit" else collect()
