import json
d = json.load(open("telegram/result.json", encoding="utf-8"))
with open("signals.jsonl", "w", encoding="utf-8") as out:
    for m in d["messages"]:
        t = m.get("text", "")
        if isinstance(t, list):
            t = "".join(x if isinstance(x, str) else x["text"] for x in t)
        if t or "photo" in m:
            out.write(json.dumps({"id": m["id"], "date": m["date"], "text": t,
                "photo": m.get("photo"), "reply": m.get("reply_to_message_id")}) + "\n")