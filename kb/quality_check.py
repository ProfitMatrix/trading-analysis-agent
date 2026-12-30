"""Step 6: quality check of kb/signals_tagged.jsonl -> prints a summary, writes kb/qc_report.txt and kb/review_sample.csv.

Win rates are DESCRIPTIVE ONLY: the channel rarely posts losses, outcomes are parsed from its own follow-ups,
and nothing here is a tested edge.
"""
import csv, json, random
from collections import Counter, defaultdict
from pathlib import Path

KB = Path(__file__).resolve().parent
WIN = {"tp1", "tp2", "tp3", "closed_profit"}
LOSS = {"sl", "closed_loss"}


def main():
    R = [json.loads(l) for l in open(KB / "signals_tagged.jsonl", encoding="utf-8")]
    lines = []
    p = lines.append

    usable = [r for r in R if not ({"not_a_call", "grouping_issue"} & set(r["flags"]))]
    chart = [r for r in usable if r["tagged_by"] != "rules"]
    known = [r for r in usable if r["outcome"] != "unknown"]
    p(f"TOTAL GROUPS: {len(R)}  (usable {len(usable)}; chart-read {len(chart)}; text-only {len(usable) - len(chart)})")
    p(f"Known outcome: {len(known)} / {len(usable)} = {100 * len(known) / len(usable):.1f}%")
    p(f"Outcomes: {dict(Counter(r['outcome'] for r in usable).most_common())}")
    p(f"Confidence: {dict(sorted(Counter(r['confidence'] for r in usable).items()))}  "
      f"(confidence 1 = {sum(r['confidence'] == 1 for r in usable)})")
    p("")

    def table(rows, title):
        p(title)
        by = defaultdict(list)
        for r in rows:
            by[r["setup_type"]].append(r)
        p(f"  {'setup_type':13} {'n':>5} {'known':>6} {'win':>5} {'loss':>5} {'be':>4} {'win%':>6}")
        for st, rs in sorted(by.items(), key=lambda x: -len(x[1])):
            w = sum(r["outcome"] in WIN for r in rs)
            l = sum(r["outcome"] in LOSS for r in rs)
            b = sum(r["outcome"] == "be" for r in rs)
            kn = w + l + b
            p(f"  {st:13} {len(rs):5} {kn:6} {w:5} {l:5} {b:4} {(100 * w / kn if kn else 0):5.1f}%")
        p("")

    table(usable, "SETUP TYPES - all usable groups (text-only groups are mostly 'unclear'):")
    table(chart, "SETUP TYPES - chart-read groups only:")
    p("Win% = wins / (wins + losses + BE) on KNOWN outcomes. DESCRIPTIVE ONLY - losses are under-reported by the")
    p("channel, so these numbers are biased upward and are a hypothesis for the agent, not a proven edge.")
    p("")

    p("CONCEPTS (chart-read): " + str(dict(Counter(c for r in chart for c in r["concept"]).most_common())))
    p("PAIRS (usable): " + str(dict(Counter(r["pair"] for r in usable).most_common(12))))
    p("TIMEFRAMES (chart-read): " + str(dict(Counter(r["timeframe"] for r in chart).most_common())))
    p("")

    # ---- weirdness
    p("FLAGS / ANOMALIES")
    flags = Counter(f for r in R for f in r["flags"])
    for f, n in flags.most_common():
        p(f"  {f:28} {n}")
    nopair = [r["signal_id"] for r in R if not r["pair"]]
    p(f"  groups with no pair: {len(nopair)} e.g. {nopair[:8]}")
    # near-duplicates: same pair+direction+entry within 24h
    dup = []
    seen = {}
    for r in sorted(R, key=lambda r: r["datetime"]):
        if r["entry"] is None or not r["pair"]:
            continue
        key = (r["pair"], r["direction"], round(r["entry"], 1))
        if key in seen and abs(int(r["datetime"][:10].replace("-", "")) - int(seen[key]["datetime"][:10].replace("-", ""))) <= 1:
            dup.append((seen[key]["signal_id"], r["signal_id"]))
        seen[key] = r
    p(f"  same pair/direction/entry within ~1 day (likely re-posts): {len(dup)} e.g. {dup[:8]}")
    conflict = [r["signal_id"] for r in R if "conflicting_outcome" in r["flags"]]
    p(f"  conflicting outcomes (win and loss words in one group): {len(conflict)} e.g. {conflict[:8]}")
    p(f"  corrected by chart review: {[r['signal_id'] for r in R if 'outcome_corrected_by_review' in r['flags']]}")
    p(f"  grouping issues (chart shows a different trade): {[r['signal_id'] for r in R if 'grouping_issue' in r['flags']]}")

    report = "\n".join(lines)
    print(report)
    (KB / "qc_report.txt").write_text(report, encoding="utf-8")

    # ---- review sample: 20 random chart-read signals (seeded so it is reproducible)
    random.seed(42)
    sample = random.sample(chart, min(20, len(chart)))
    with open(KB / "review_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["signal_id", "datetime", "pair", "direction", "timeframe", "setup_type", "concept", "evidence",
                    "confidence", "outcome", "photo_path"])
        for r in sorted(sample, key=lambda r: r["datetime"]):
            w.writerow([r["signal_id"], r["datetime"][:16], r["pair"], r["direction"], r["timeframe"], r["setup_type"],
                        ",".join(r["concept"]), r["evidence"], r["confidence"], r["outcome"],
                        r["photos"][0] if r["photos"] else ""])
    print(f"\nwrote kb/qc_report.txt and kb/review_sample.csv ({len(sample)} rows)")


if __name__ == "__main__":
    main()
