"""Step 4a: resumable transcription of the mentorship videos.

Each video is cut into 10-minute pieces. Each finished piece is saved to
videos/.parts/<video>/NNN.txt, so a crash, sleep or reboot only loses the piece
in progress. Re-run the script and it carries on where it stopped. When all
pieces of a video are done they are joined into videos/<video>.txt with absolute
[seconds] timestamps, the same format as before.

When every video is done it builds kb/video_chunks.jsonl and reloads Chroma, so
the agent's "lessons" collection picks the transcripts up automatically.

Everything stays under videos/ (gitignored, proprietary course material) except
the derived chunk file, which is gitignored too.

    python kb/transcribe_chunks.py            # run / resume
    python kb/transcribe_chunks.py --status   # progress only
"""
import ctypes
import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = ROOT / "videos"
PARTS = VIDEOS / ".parts"
PIECE_S = 600            # 10-minute pieces
MODEL = "medium"         # same model as the existing partial transcript


def _below_normal_priority():
    """Keep the laptop usable while this grinds on the CPU."""
    if os.name == "nt":
        BELOW_NORMAL = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)


def _videos():
    return sorted(Path(p) for p in glob.glob(str(VIDEOS / "*.mp4")) + glob.glob(str(VIDEOS / "*.MP4"))
                  if Path(p).is_file())


def _dedupe(paths):
    seen, out = set(), []
    for p in paths:
        k = str(p).lower()
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def _part_dir(video: Path) -> Path:
    return PARTS / video.stem


def _seed_from_partial(video: Path, n_pieces: int):
    """Turn an old <video>.txt.partial into finished pieces (only pieces it fully covers)."""
    partial = Path(str(video) + ".txt.partial")
    if not partial.exists():
        return
    rows = []
    for line in partial.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\[(\d+)\]\s?(.*)", line)
        if m:
            rows.append((int(m.group(1)), m.group(2)))
    if not rows:
        return
    last = rows[-1][0]
    pdir = _part_dir(video)
    pdir.mkdir(parents=True, exist_ok=True)
    for i in range(n_pieces):
        start, end = i * PIECE_S, (i + 1) * PIECE_S
        if end > last:
            break  # the piece the old run died in gets redone
        f = pdir / f"{i:03d}.txt"
        if not f.exists():
            f.write_text("".join(f"[{t}] {s}\n" for t, s in rows if start <= t < end), encoding="utf-8")
            print(f"  seeded piece {i} from the old partial transcript", flush=True)


def _join(video: Path, n_pieces: int):
    pdir = _part_dir(video)
    text = "".join((pdir / f"{i:03d}.txt").read_text(encoding="utf-8") for i in range(n_pieces))
    Path(str(video) + ".txt").write_text(text, encoding="utf-8")


def status():
    for v in _dedupe(_videos()):
        pdir = _part_dir(v)
        done = len(list(pdir.glob("*.txt"))) if pdir.exists() else 0
        full = Path(str(v) + ".txt")
        state = "COMPLETE" if full.exists() and full.stat().st_size > 0 else f"{done} pieces done"
        print(f"{v.name}: {state}")


def main():
    if "--status" in sys.argv:
        status()
        return
    _below_normal_priority()
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    model = None
    for video in _dedupe(_videos()):
        full = Path(str(video) + ".txt")
        if full.exists() and full.stat().st_size > 0:
            print(f"{video.name}: already transcribed", flush=True)
            continue
        print(f"{video.name}: decoding audio...", flush=True)
        audio = decode_audio(str(video), sampling_rate=16000)
        n = -(-len(audio) // (16000 * PIECE_S))
        print(f"  {len(audio) / 16000 / 60:.1f} min, {n} pieces", flush=True)
        _seed_from_partial(video, n)
        pdir = _part_dir(video)
        pdir.mkdir(parents=True, exist_ok=True)

        for i in range(n):
            out = pdir / f"{i:03d}.txt"
            if out.exists():
                continue
            if model is None:
                model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=8)
            t0 = time.time()
            piece = audio[i * PIECE_S * 16000:(i + 1) * PIECE_S * 16000]
            # language forced: auto-detect picked Welsh on the quiet intro and output garbage
            segs, _ = model.transcribe(piece, language="en", vad_filter=True)
            lines = [f"[{int(s.start) + i * PIECE_S}] {s.text.strip()}\n" for s in segs]
            tmp = out.with_suffix(".tmp")
            tmp.write_text("".join(lines), encoding="utf-8")
            os.replace(tmp, out)
            print(f"  piece {i + 1}/{n} done in {(time.time() - t0) / 60:.1f} min", flush=True)

        _join(video, n)
        old = Path(str(video) + ".txt.partial")
        if old.exists():
            old.unlink()
        print(f"DONE {video.name}", flush=True)
        del audio

    print("All videos transcribed. Building lesson chunks and reloading the knowledge base...", flush=True)
    py = sys.executable
    subprocess.run([py, str(ROOT / "kb" / "build_video_chunks.py")], check=True, cwd=ROOT)
    subprocess.run([py, str(ROOT / "kb" / "load_chroma.py")], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
