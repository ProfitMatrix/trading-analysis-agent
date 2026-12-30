from faster_whisper import WhisperModel
import glob
m = WhisperModel("medium", device="cpu", compute_type="int8")
for f in glob.glob("videos/*.mp4"):
    segs, _ = m.transcribe(f)
    with open(f + ".txt", "w", encoding="utf-8") as out:
        for s in segs:
            out.write(f"[{s.start:.0f}] {s.text}\n")
