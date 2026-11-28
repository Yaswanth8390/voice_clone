"""Build an RVC training dataset of ONE narrator from raw downloads.

Pipeline per file in raw/:
  1. Demucs (htdemucs, vocals stem) removes music/SFX
  2. Whisper (base) finds sentence timestamps
  3. Segments are merged/split into 3-10 s clips
  4. Resemblyzer compares each clip with the reference narrator (ROBLOX.mpeg);
     clips below --threshold (other characters, shouts, leftover SFX) are dropped
  5. Kept clips: trimmed, peak-normalised, 40 kHz mono 16-bit -> dataset/narrator/

Usage: python clean.py [--ref PATH] [--threshold 0.75]
Outputs: dataset/narrator/*.wav, dataset/metadata.csv, dataset/rejected/ (for inspection)
"""
import argparse, csv, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

ROOT = Path(__file__).parent
RAW, SEP, DATA = ROOT / "raw", ROOT / "sep", ROOT / "dataset"
OUT, REJ = DATA / "narrator", DATA / "rejected"
SR_OUT = 40000
MIN_S, MAX_S = 3.0, 10.0


def separate(path: Path) -> Path:
    vocals = SEP / "htdemucs" / path.stem / "vocals.wav"
    if not vocals.exists():
        subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "--two-stems", "vocals",
                        "-o", str(SEP), str(path)], check=True)
    return vocals


def chunk_segments(segments):
    """Merge short Whisper segments and split long ones into MIN_S..MAX_S windows."""
    out, cur = [], None
    for s in segments:
        a, b, t = s["start"], s["end"], s["text"].strip()
        if cur and (b - cur[0]) <= MAX_S and (a - cur[1]) < 0.6:
            cur = [cur[0], b, cur[2] + " " + t]
        else:
            if cur:
                out.append(cur)
            cur = [a, b, t]
    if cur:
        out.append(cur)
    final = []
    for a, b, t in out:
        n = int(np.ceil((b - a) / MAX_S))
        step = (b - a) / n
        for i in range(n):
            final.append((a + i * step, a + (i + 1) * step, t if n == 1 else f"{t} [part {i+1}/{n}]"))
    return [c for c in final if c[1] - c[0] >= MIN_S]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(ROOT.parent / "ROBLOX.mpeg"))
    ap.add_argument("--threshold", type=float, default=0.75)
    args = ap.parse_args()

    import whisper
    from resemblyzer import VoiceEncoder, preprocess_wav

    for d in (OUT, REJ):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    enc = VoiceEncoder("cpu")
    ref_voc = separate(Path(args.ref))
    ref_emb = enc.embed_utterance(preprocess_wav(ref_voc))
    print(f"Reference vocals: {ref_voc}")

    asr = whisper.load_model("base")
    rows, kept_s, total_s = [], 0.0, 0.0
    files = sorted(RAW.glob("*.wav"))
    if not files:
        sys.exit("No WAVs in raw/ - run collect.py first.")

    for f in files:
        voc = separate(f)
        y, sr = librosa.load(voc, sr=SR_OUT, mono=True)
        segs = asr.transcribe(str(voc), fp16=False, language="en")["segments"]
        for i, (a, b, text) in enumerate(chunk_segments(segs)):
            clip = y[int(a * sr):int(b * sr)]
            clip, _ = librosa.effects.trim(clip, top_db=40)
            dur = len(clip) / sr
            if dur < MIN_S * 0.8:
                continue
            total_s += dur
            sim = float(np.dot(ref_emb, enc.embed_utterance(preprocess_wav(clip, source_sr=sr))))
            clip = 0.95 * clip / (np.abs(clip).max() + 1e-9)
            name = f"{f.stem}_{i:04d}.wav"
            keep = sim >= args.threshold
            sf.write((OUT if keep else REJ) / name, clip, sr, subtype="PCM_16")
            rows.append([name, f"{a:.2f}", f"{b:.2f}", f"{dur:.2f}", f"{sim:.3f}", int(keep), text])
            if keep:
                kept_s += dur

    with open(DATA / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "start", "end", "dur", "similarity", "kept", "text"])
        w.writerows(rows)

    sims = np.array([float(r[4]) for r in rows])
    print(f"\nClips: {len(rows)}  kept: {int(sum(r[5] for r in rows))}")
    print(f"Similarity  min {sims.min():.2f}  median {np.median(sims):.2f}  max {sims.max():.2f}")
    print(f"Speech total {total_s/60:.1f} min  ->  KEPT {kept_s/60:.1f} min in {OUT}")
    if kept_s < 300:
        print("WARNING: under 5 min kept. Lower --threshold slightly or add another video.")


if __name__ == "__main__":
    main()
