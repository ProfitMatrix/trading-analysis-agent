"""In-session vision tagging helper (no API). Claude reads the images itself, newest groups first.

    python kb/session_batch.py next  [--images 25]   # prints next batch + writes resized copies to a temp dir
    python kb/session_batch.py save  <tags.json>     # validates against taxonomy, appends to vision_results.jsonl
    python kb/session_batch.py status

Same output format as kb/vision_tag.py, with model="in-session".
"""
import argparse, json, os, sys, tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from PIL import Image

KB = Path(__file__).resolve().parent
ROOT = KB.parent
RESULTS = KB / "vision_results.jsonl"
NY = ZoneInfo("America/New_York")
MAX_PER_GROUP = 4
THUMB = 1000
OUT_DIR = Path(os.environ.get("KB_THUMBS", Path(tempfile.gettempdir()) / "kb_thumbs"))
tax = yaml.safe_load(open(KB / "taxonomy.yaml", encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def pick(g):
    # call/before-call photos first, then the rest in time order (earliest after-call photo is usually the setup chart)
    ms = [m for m in g["messages"] if m["photo"]]
    ms.sort(key=lambda m: (0 if m["role"] == "call" or m["link"] == "lone_photo_before_call" else 1, m["datetime"]))  # setup charts first, then in time order
    return ms[:MAX_PER_GROUP]


def nxt(n_images):
    done = {r["signal_id"] for r in load_jsonl(RESULTS)}
    groups = [g for g in load_jsonl(KB / "signal_groups.jsonl") if g["photos"] and g["group_id"] not in done]
    groups.sort(key=lambda g: g["datetime"], reverse=True)
    rules = {r["signal_id"]: r for r in load_jsonl(KB / "rules_tagged.jsonl")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    used = 0
    for g in groups:
        imgs = pick(g)
        if used and used + len(imgs) > n_images:
            break
        used += len(imgs)
        keep = {m["id"] for m in imgs}
        r = rules[g["group_id"]]
        ny = datetime.fromisoformat(g["datetime"]).astimezone(NY)
        print(f"\n### {g['group_id']} | {ny:%Y-%m-%d %H:%M} NY | pair={g['pair']} dir={g['direction']} "
              f"entry={r['entry']} stop={r['stop']} tps={r['targets']} | outcome(rules)={r['outcome']}")
        for m in g["messages"]:
            t = (m["text"] or "").replace("\n", " / ")[:200]
            img = ""
            if m["id"] in keep:
                src = ROOT / "telegram" / m["photo"]
                dst = OUT_DIR / f"{g['group_id']}_{m['id']}.jpg"
                im = Image.open(src).convert("RGB")
                im.thumbnail((THUMB, THUMB))
                im.save(dst, "JPEG", quality=82)
                img = f"  IMG={dst}"
            elif m["photo"]:
                img = "  (image skipped, cap)"
            print(f"  [{m['id']} {m['role'][:5]}] {t}{img}")
    print(f"\n{used} images; {len(groups)} photo groups remaining before this batch")


def save(path):
    data = json.load(open(path, encoding="utf-8"))
    ok = []
    for d in data:
        assert d["setup_type"] in tax["setup_type"], d
        assert d["timeframe"] in tax["timeframe"], d
        assert all(c in tax["concept"] for c in d["concept"]), d
        assert d["confidence"] in (1, 2, 3), d
        assert d["evidence"].strip(), d
        d.setdefault("images", []); d.setdefault("notes", "")
        for k in ("pair", "direction", "entry_on_chart", "stop_on_chart"):
            d.setdefault(k, None)
        d.setdefault("targets_on_chart", [])
        d["model"] = "in-session"
        ok.append(d)
    done = {r["signal_id"] for r in load_jsonl(RESULTS)}
    with open(RESULTS, "a", encoding="utf-8") as f:
        for d in ok:
            if d["signal_id"] not in done:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    status()


def status():
    total = sum(1 for g in load_jsonl(KB / "signal_groups.jsonl") if g["photos"])
    print(f"vision-tagged {len(load_jsonl(RESULTS))} / {total} photo groups")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("next"); a1.add_argument("--images", type=int, default=25)
    a2 = sp.add_parser("save"); a2.add_argument("path")
    sp.add_parser("status")
    a = ap.parse_args()
    {"next": lambda: nxt(a.images), "save": lambda: save(a.path), "status": status}[a.cmd]()
