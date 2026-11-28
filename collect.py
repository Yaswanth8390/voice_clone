"""Download audio-only WAV from YouTube links into raw/.
Usage: python collect.py <url> [<url> ...]   or   python collect.py links.txt
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "raw"
RAW.mkdir(exist_ok=True)

urls = []
for a in sys.argv[1:]:
    p = Path(a)
    urls += [l.strip() for l in p.read_text().splitlines() if l.strip()] if p.is_file() else [a]
if not urls:
    sys.exit(__doc__)

for u in urls:
    subprocess.run([sys.executable, "-m", "yt_dlp", "-x", "--audio-format", "wav",
                    "-o", str(RAW / "%(id)s.%(ext)s"), u], check=True)
print("Downloaded to", RAW)
