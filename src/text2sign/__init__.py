"""Isharaa Text -> Sign: English text to ASL gloss to animated avatar.

    from text2sign import translate
    result = translate("What is your name?")
    result["sentences"][0]["gloss"]   # -> ['YOUR', 'NAME', 'WHAT']
"""

import json
import os
from functools import lru_cache

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_json(name: str) -> dict:
    """Load a data file; cached, but reloaded when the file changes on disk."""
    path = os.path.join(DATA_DIR, name)
    return _load_json(path, os.path.getmtime(path))


@lru_cache(maxsize=16)
def _load_json(path: str, mtime: float) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Motion captured from real signers; for a word in both files the first one wins.
CLIP_FILES = ("clips.json", "clips_wlasl.json")
DATASETS = {"clips.json": "ASL Citizen", "clips_wlasl.json": "WLASL"}
# what a clip stands for, where the dataset's name for it is not the English word
CLIP_WORDS = {"HURDLE-TRIP1": ["hurdle", "stumble"], "LEFT": ["left-side"]}
CLIP_CATS = {"WHATFOR1": "wh"}
CLIP_NAMES = {"LOOKAPPEARANCE": "LOOK"}


def data_stamp() -> tuple:
    """Changes whenever a vocabulary file changes, so that caches built from them stay right."""
    paths = (os.path.join(DATA_DIR, n) for n in ("lexicon.json", "words.json", *CLIP_FILES))
    return tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in paths)


def _clips(files) -> dict:
    out = {}
    for name in files:
        if os.path.exists(os.path.join(DATA_DIR, name)):
            for gloss, clip in load_json(name)["clips"].items():
                out.setdefault(gloss, {**clip, "dataset": DATASETS[name]})
    return out


def clip_signs(*files) -> dict:
    """Signs captured from real signers (src/signs/export_motion.py for ASL
    Citizen, src/signs/wlasl_signs.py for WLASL, then
    static/text2sign/tools/retarget.mjs), as lexicon entries. A word that
    already has a hand-authored sign keeps it."""
    return _clip_signs(files or CLIP_FILES, data_stamp())


@lru_cache(maxsize=8)
def _clip_signs(files: tuple, stamp: tuple) -> dict:
    lex = load_json("lexicon.json")["signs"]
    taken = {w.lower() for e in lex.values() for w in e["words"]}
    # the role decides about word order (src/text2sign/translator.py); most signs are ordinary content words
    role = {w: cat for cat, words in load_json("words.json")["cats"].items() for w in words}
    out = {}
    for gloss, clip in _clips(files).items():
        words = [w for w in CLIP_WORDS.get(gloss, [clip["word"]]) if w.lower() not in taken]
        if gloss in lex or not words or not clip.get("r"):
            continue
        taken.update(w.lower() for w in words)
        out[gloss] = {"words": words, "cat": CLIP_CATS.get(gloss) or role.get(clip["word"].lower(), "noun"), "clip": True,
                      "desc": f"Captured from a real signer ({clip['dataset']}) and retargeted to the avatar."}
    return out


def sign_data() -> dict:
    """Everything the browser renderer needs: handshapes, the hand-authored
    lexicon, and the captured signs with their motion."""
    clips = clip_signs()
    motion = _clips(CLIP_FILES)
    return {
        "handshapes": load_json("handshapes.json"),
        "lexicon": load_json("lexicon.json"),
        "captured": {g: {**e, "fps": motion[g]["fps"], "r": motion[g]["r"], "l": motion[g]["l"]} for g, e in clips.items()},
    }


from .translator import translate  # noqa: E402

__all__ = ["translate", "sign_data", "load_json", "clip_signs"]
