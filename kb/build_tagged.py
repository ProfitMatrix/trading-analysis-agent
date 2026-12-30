"""Step 3c: merge rules_tagged.jsonl (text) + vision_results.jsonl (charts) -> signals_tagged.jsonl.

Text-stated levels win over chart-read levels; chart fills gaps. Outcome/r_multiple stay text-only
(follow-up messages), never from the chart read.
"""
import json
from pathlib import Path

from tag_rules import r_multiple

KB = Path(__file__).resolve().parent
FIELDS = ["signal_id", "source", "datetime", "pair", "direction", "entry", "stop", "targets", "timeframe", "session",
          "setup_type", "concept", "outcome", "r_multiple", "news_context", "message_ids", "photos", "text",
          "evidence", "confidence",
          # extras beyond the requested schema
          "result_pips", "tv_links", "tagged_by", "levels_from", "flags", "chart_notes"]


def load(p):
    p = KB / p
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def main():
    vis = {v["signal_id"]: v for v in load("vision_results.jsonl")}
    out = []
    for r in load("rules_tagged.jsonl"):
        v = vis.get(r["signal_id"])
        r["levels_from"] = "text" if (r["entry"] or r["stop"] or r["targets"]) else None
        r["chart_notes"] = None
        if v:
            r.update(setup_type=v["setup_type"], concept=v["concept"], evidence=v["evidence"],
                     confidence=v["confidence"], tagged_by=v.get("model", "vision"),
                     chart_notes=v.get("notes") or None)
            if v["timeframe"] != "unknown":
                r["timeframe"] = v["timeframe"]
            fix = v.get("outcome_fix")   # reviewer re-attributed follow-up messages (still from the chat, never invented)
            if fix:
                r["outcome"], r["result_pips"] = fix["outcome"], fix.get("result_pips")
                r["flags"] = r["flags"] + ["outcome_corrected_by_review"]
                r["chart_notes"] = ((v.get("notes") or "") + " | outcome fix: " + fix["reason"]).strip(" |")
            if v.get("news_context"):    # e.g. US economic-calendar marker at the entry time on the chart
                r["news_context"] = ", ".join(x for x in (r["news_context"], v["news_context"]) if x)
            r["pair"] = r["pair"] or v.get("pair")
            r["direction"] = r["direction"] or v.get("direction")
            used_chart = False
            if r["entry"] is None and v.get("entry_on_chart"):
                r["entry"], used_chart = v["entry_on_chart"], True
            if r["stop"] is None and v.get("stop_on_chart"):
                r["stop"], used_chart = v["stop_on_chart"], True
            if not r["targets"] and v.get("targets_on_chart"):
                r["targets"], used_chart = v["targets_on_chart"], True
            if used_chart:
                r["levels_from"] = "chart" if r["levels_from"] is None else "text+chart"
            # R only from text-stated levels: chart drawings usually show the final target, while
            # "tp 1" in the chat is called much earlier, so chart targets would inflate R.
            if r["levels_from"] != "text":
                r["r_multiple"] = r_multiple(r["direction"], r["entry"], r["stop"], [], r["outcome"]) \
                    if r["outcome"] in ("sl", "be") else None
        notes = (r.get("chart_notes") or "").upper()
        for marker, flag in (("DUPLICATE", "duplicate_repost"), ("GROUPING ISSUE", "grouping_issue"),
                             ("NOT A CALL", "not_a_call"), ("FLIP-FLOP", "flip_flop_sequence")):
            if marker in notes and flag not in r["flags"]:
                r["flags"] = r["flags"] + [flag]
        out.append({k: r.get(k) for k in FIELDS})
    with open(KB / "signals_tagged.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"signals_tagged: {len(out)} groups, {len(vis)} with chart tags")


if __name__ == "__main__":
    main()
