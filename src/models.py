"""Download and verify Ishaara's trained model weights.

The weights are too big for git, so they live as assets on a GitHub release
and are fetched on first run. Every file is checked against a SHA-256 hash, so
a partial or corrupted download is never loaded.

    uv run python src/models.py              # the two models the app needs
    uv run python src/models.py --all        # also the DETR base checkpoint used for training
    uv run python src/models.py --from DIR   # copy (and verify) weights you already have
"""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRETRAINED = os.path.join(ROOT, "pretrained")
RELEASE_URL = os.environ.get(
    "ISHAARA_MODELS_URL",
    "https://github.com/shanmuckh/isharaa/releases/download/models-v1",
)

# name -> (sha256, size in bytes, needed by the app)
MODELS = {
    "signs200.pt": ("065bec74aa2b5e3d61738e61d55d3215b0cbd661ace3d400be177bb4e822d7a1", 4_409_715, True),
    "ishaara_5class.pt": ("0c663862f7b3841515413a89fb9b9ab5efcaa75eafc7ba7aa8919705944a920b", 108_083_964, True),
    "4426_model.pt": ("9be9169777b8c2fdfd2c5566a9e8e314626606c75cf6f0bce65eda5e5006e0d5", 108_081_916, False),
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(name):
    """True if pretrained/<name> exists and is the exact expected file."""
    path = os.path.join(PRETRAINED, name)
    sha, size, _ = MODELS[name]
    return os.path.isfile(path) and os.path.getsize(path) == size and _sha256(path) == sha


def _install(src, name):
    """Verify src against the expected hash, then move it into pretrained/."""
    sha, size, _ = MODELS[name]
    got = _sha256(src)
    if os.path.getsize(src) != size or got != sha:
        raise RuntimeError(f"{name}: checksum mismatch (expected {sha[:12]}…, got {got[:12]}…)")
    os.makedirs(PRETRAINED, exist_ok=True)
    shutil.move(src, os.path.join(PRETRAINED, name))


def _download(name):
    url = f"{RELEASE_URL}/{name}"
    size = MODELS[name][1]
    fd, tmp = tempfile.mkstemp(dir=ROOT, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            done = 0
            while block := resp.read(1 << 20):
                out.write(block)
                done += len(block)
                print(f"\r  {name}: {done / 1e6:6.1f} / {size / 1e6:.1f} MB", end="", flush=True)
        print()
        _install(tmp, name)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def ensure(names=None, quiet=False):
    """Download any missing or invalid weights. Returns the names that are still missing."""
    names = names or [n for n, (_, _, needed) in MODELS.items() if needed]
    missing = []
    for name in names:
        if is_valid(name):
            continue
        if not quiet:
            print(f"Downloading {name} from {RELEASE_URL}")
        try:
            _download(name)
        except Exception as e:  # network down, release not published yet, bad checksum
            print(f"  Could not get {name}: {e}", file=sys.stderr)
            missing.append(name)
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true", help="also fetch the DETR base checkpoint used by src/train.py")
    ap.add_argument("--from", dest="src", metavar="DIR", help="copy weights from a local folder instead of downloading")
    args = ap.parse_args()
    names = list(MODELS) if args.all or args.src else None

    if args.src:
        for name in names:
            path = os.path.join(args.src, name)
            if not os.path.isfile(path):
                print(f"  {name}: not in {args.src}, skipped")
                continue
            tmp = os.path.join(ROOT, name + ".part")
            shutil.copyfile(path, tmp)
            try:
                _install(tmp, name)
                print(f"  {name}: verified and copied")
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        return

    missing = ensure(names)
    if missing:
        sys.exit(f"Missing: {', '.join(missing)}")
    print("All model weights are present and verified.")


if __name__ == "__main__":
    main()
