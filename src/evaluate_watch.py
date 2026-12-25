"""How well does the Watch tab follow real speech?

    uv run python src/evaluate_watch.py talk.mp4 --captions talk.srt --out units.json
    uv run python src/evaluate_watch.py talk.mp4 --captions talk.srt --out units.json --live
    node static/watch/tools/simulate.mjs units.json

Reports the word error rate against human captions, how many of the important
words have a sign, and with --live how long after it was said each clause was
ready. The live run feeds the sound in piece by piece, the way it arrives from
a browser tab, and counts the time recognition takes on this computer. The
units it writes go into the pacing simulation.
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from interpreter import LiveSession, interpreter  # noqa: E402
from speech import SAMPLE_RATE, recognizer  # noqa: E402
from text2sign.evaluate import edit_distance  # noqa: E402

STEP = 0.5               # seconds of sound the browser collects before it asks again


def spoken_words(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower().replace("’", "'").replace("%", " percent "))
    return re.sub(r"[^a-z0-9' ]", " ", text).split()


def captions(path):
    with open(path, encoding="utf-8-sig") as f:
        lines = [ln.strip() for ln in f if not re.match(r"^\s*(\d+|[\d:,. ]+-->[\d:,. ]+)\s*$", ln)]
    return re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", " ".join(lines))


def play_live(media):
    """Units with "heard": the moment (in video time) at which each was ready."""
    session, units, clock, sent = LiveSession(), [], 0.0, 0.0
    end = media.duration
    while sent < end:
        clock = max(clock, sent + STEP)                       # wait for enough new sound
        audio, _ = media.read(sent, clock - sent)
        t0 = time.perf_counter()
        found = session.feed((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes(), final=clock >= end)
        sent = clock
        clock += time.perf_counter() - t0                     # sound goes on while we think
        units += [{**u, "heard": round(clock, 2)} for u in found["units"]]
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--captions", help="human captions (.srt)")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--out", help="write the units here")
    args = ap.parse_args()

    recognizer.load()
    media = interpreter.open(args.video)
    media.read(media.duration or 0, 1)                        # let the soundtrack finish decoding
    t0 = time.perf_counter()
    units = play_live(media) if args.live else [r for r in media.units(0, float("inf")) if "text" in r]
    seconds = time.perf_counter() - t0
    signs = [s for u in units for s in u["signs"]]
    known = sum(s["kind"] == "sign" for s in signs)
    print(f"{os.path.basename(args.video)}: {media.duration:.0f} s, understood in {seconds:.1f} s; "
          f"{len(units)} clauses, {len(signs)} signs, {100 * known / max(1, len(signs)):.0f}% in the lexicon")
    if args.captions:
        said, heard = spoken_words(captions(args.captions)), spoken_words(" ".join(u["text"] for u in units))
        print(f"  word error rate {100 * edit_distance(heard, said) / len(said):.1f}% ({len(said)} words)")
    if args.live:
        delay = np.array([u["heard"] - u["t1"] for u in units])
        length = np.array([u["t1"] - u["t0"] for u in units])
        print(f"  ready {np.median(delay):.1f} s (median) and {np.percentile(delay, 95):.1f} s (95%) after the end of a clause; "
              f"clauses last {np.median(length):.1f} s")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"units": units, "duration": media.duration}, f)


if __name__ == "__main__":
    main()
