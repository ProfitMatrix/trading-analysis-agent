"""Transcribe only videos whose .txt is missing or empty. Same model/format as ../transcribe.py.
Writes <video>.txt.partial while running, renames on completion."""
import glob, os, sys, time
from faster_whisper import WhisperModel

todo = [f for f in sorted(glob.glob("videos/*.mp4"))
        if not os.path.exists(f + ".txt") or os.path.getsize(f + ".txt") == 0]
print("to transcribe:", todo, flush=True)
if not todo:
    sys.exit(0)
m = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=8)
for f in todo:
    t0 = time.time()
    # language forced: auto-detect picked Welsh on the quiet intro and output garbage
    segs, info = m.transcribe(f, language="en", vad_filter=True)
    print(f"{f}: duration {info.duration/60:.1f} min", flush=True)
    tmp = f + ".txt.partial"
    last = 0.0
    with open(tmp, "w", encoding="utf-8") as out:
        for s in segs:
            out.write(f"[{s.start:.0f}] {s.text}\n")
            out.flush()
            if s.start - last >= 300:
                last = s.start
                print(f"  {s.start/60:.0f} min done ({(time.time()-t0)/60:.1f} min elapsed)", flush=True)
    os.replace(tmp, f + ".txt")
    print(f"DONE {f} in {(time.time()-t0)/60:.1f} min", flush=True)
