"""Turns running speech into signs, for the Watch tab.

There are two ways in:

* Media: a video the user opened. Its soundtrack is decoded in the background
  and transcribed ahead of the playhead, so the avatar can start on time.
* LiveSession: sound from a browser tab or the microphone, which arrives piece
  by piece. Whisper reads the last few seconds again and again, and words count
  as heard once two readings in a row agree on them ("local agreement",
  Macháček et al. 2023).

Both produce units: a clause with its start and end time, its English words and
its signs. The browser fits the signs into the time there is
(static/watch/pacing.js).
"""

import os
import re
import secrets
import threading
import time

import numpy as np

from speech import SAMPLE_RATE, recognizer
from text2sign import clip_signs, load_json
from text2sign.translator import translate_sentence

WINDOW = 28.0            # seconds of soundtrack read at a time (Whisper sees 30)
PAUSE = 0.7              # a gap this long between two words ends a clause
CLAUSE_WORDS = 5         # from here on a comma ends the clause
LONG_CLAUSE = 9          # from here on a conjunction starts a new one
MAX_CLAUSE = 16
CONJUNCTIONS = {"and", "but", "because", "so", "or", "when", "while", "where", "which", "who", "although",
                "if", "then", "until", "unless", "before", "after", "since"}
# little words that belong to what follows them, so a long clause may be cut before but not after one
LINKS = CONJUNCTIONS | {"to", "of", "in", "on", "at", "for", "with", "from", "by", "about", "into", "than", "as", "that",
                        "the", "a", "an", "this", "these", "those", "my", "your", "our", "their", "his", "her", "its",
                        "i", "you", "we", "they", "he", "she", "it", "is", "are", "was", "were", "can", "will", "not"}
ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "u.s.", "u.k.", "prof.", "no."}


# ------------------------------------------------------------------ clauses
def ends_sentence(word):
    word = word.strip().lower().rstrip("\"')")
    return word.endswith((".", "!", "?", "…")) and word not in ABBREVIATIONS


def plain(word):
    return re.sub(r"[^\w']", "", word.lower())


def split_units(words, long_clause=LONG_CLAUSE, max_clause=MAX_CLAUSE):
    """[(text, start, end)] -> (finished clauses, words still waiting for theirs to end).
    Whisper writes a space in front of a new word; "2" + ",000" belong together."""
    units, cur = [], []
    for w in words:
        if cur and w[0][:1].isspace():
            before, n = cur[-1][0].strip(), len(cur)
            if (ends_sentence(before) or w[1] - cur[-1][2] >= PAUSE
                    or (n >= CLAUSE_WORDS and before.endswith((",", ";", ":", "-", "—")))
                    or (n >= long_clause and plain(w[0]) in CONJUNCTIONS)):
                units.append(cur)
                cur = []
            elif n >= max_clause:
                k = best_cut(cur + [w])
                units.append(cur[:k])
                cur = cur[k:]
        cur.append(w)
    return units, cur


def best_cut(words):
    """Where to cut a clause that got too long: at the longest pause in its second half, before a little word."""
    def score(k):
        return (words[k][1] - words[k - 1][2] + 0.2 * (plain(words[k][0]) in LINKS) - 0.4 * (plain(words[k - 1][0]) in LINKS))
    return max((k for k in range(len(words) // 2, len(words)) if words[k][0][:1].isspace()), key=score)


def make_unit(words, tense=None):
    """Translate one clause: its words with their times, and its signs. `tense` is
    that of the clause before: like a signer telling a story, the avatar marks the
    past or the future once and not again in every sentence."""
    text = re.sub(r"\s+", " ", "".join(w[0] for w in words)).strip()
    spoken = []
    for w, t0, t1 in words:
        if spoken and not w[:1].isspace():                   # "2" + ",000"
            spoken[-1][0] += w
            spoken[-1][2] = round(t1, 2)
        else:
            spoken.append([w.strip(), round(t0, 2), round(t1, 2)])
    s = translate_sentence(text)
    marks = [[] for _ in s["tokens"]]
    for span in s["nmm"]:
        for i in range(span["from"], span["to"] + 1):
            marks[i].append(span["type"])
    signs = []
    for i, (token, nmm) in enumerate(zip(s["tokens"], marks)):
        if token["src"] in {"(past)", "(future)"} and s["tense"] == tense:
            continue
        if signs and token["cat"] != "num" and token.get("sign", "") == signs[-1].get("id"):
            continue                                         # get in the car and drive: CAR says both
        sign = {"kind": "fs", "word": token["fs"]} if "fs" in token else {"kind": "sign", "id": token["sign"]}
        # "we know what it is" asks nothing: WHAT only links two clauses
        links = token["cat"] == "wh" and s["type"] != "wh" and i < len(s["tokens"]) - 1
        signs.append({**sign, "gloss": token["gloss"], "weight": WEIGHTS["conj"] if links else weight(token), "nmm": nmm,
                      "joined": bool(signs) and belongs(token, s["tokens"][i - 1])})
    return {"t0": round(words[0][1], 2), "t1": round(words[-1][2], 2), "text": text, "tense": s["tense"],
            "words": spoken, "signs": signs}


# How much of the meaning a sign carries, by its role in the sentence. When there
# is no time to sign everything, the browser leaves out the lightest signs first.
WEIGHTS = {"neg": 10, "wh": 9, "num": 7, "proper": 6, "noun": 6, "verb": 6, "adj": 5, "time": 5, "modal": 5,
           "conj": 3, "poss": 3, "pron": 3, "adv": 3, "prep": 2, "interj": 2, "tense": 1.5}


NUMERIC = {"point", "percent", "billion", "billions", "trillion", "trillions"}


def belongs(token, before):
    """Is a sign wrong without the one before it, and the other way round? TWO is not TWO THOUSAND,
    KNOW is not NOT KNOW, ONE PERCENT is not LESS THAN ONE PERCENT. The browser signs both or neither."""
    a, b = (t["cat"] == "num" or t["src"].lower() in NUMERIC for t in (before, token))
    return before["cat"] == "neg" or (a and b) or "than" in (before["src"].lower(), token["src"].lower())


def weight(token):
    own, said = load_json("words.json")["weights"], token["src"].lower()
    if said in own:
        return own[said]
    if "fs" in token:                    # names matter; other spelled words are rare or unknown
        return 6 if token["src"][:1].isupper() else 4
    word = clip_signs().get(token["sign"], {}).get("words", [token["sign"].lower()])[0]
    return own.get(word, WEIGHTS.get(token["cat"], 6))


# ------------------------------------------------------------------ a video file
class Media:
    """The soundtrack of one video, decoded in the background and transcribed on request."""

    def __init__(self, path, delete=False):
        self.id = secrets.token_hex(8)
        self.duration = self.error = None
        self._blocks, self._samples, self._done = [], 0, False
        self._changed = threading.Condition()
        self._windows = []               # (from, to, clauses, reaches the end) already transcribed
        self.closed = False
        threading.Thread(target=self._decode, args=(path, delete), daemon=True).start()

    def _decode(self, path, delete):
        import av
        try:
            with av.open(path) as video:
                if not video.streams.audio:
                    self.error = "This video has no sound."
                    return
                if video.duration:
                    self.duration = video.duration / av.time_base
                to_speech = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
                for frame in video.decode(video.streams.audio[0]):
                    if self.closed:
                        return
                    # keep sample numbers equal to video time, also when sound starts late or skips
                    late = int((frame.time or 0) * SAMPLE_RATE) - self._samples if frame.time is not None else 0
                    if late > SAMPLE_RATE // 5:
                        self._add(np.zeros(late, np.int16))
                    for piece in to_speech.resample(frame):
                        self._add(piece.to_ndarray().reshape(-1).astype(np.int16))
        except Exception as e:
            print(f"[ishaara] could not decode {path}: {e}")
            if not self._samples:
                self.error = "This file could not be read as a video."
        finally:
            if delete:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            with self._changed:
                self._done = True
                self._changed.notify_all()

    def _add(self, samples):
        with self._changed:
            self._blocks.append(samples)
            self._samples += len(samples)
            self._changed.notify_all()

    def wait_until_readable(self, timeout=20):
        """Wait for the first sound; raises ValueError if there is none."""
        with self._changed:
            self._changed.wait_for(lambda: self._samples or self._done, timeout)
        if self.error or not self._samples:
            raise ValueError(self.error or "This video took too long to read.")

    def read(self, start, seconds):
        """-> (samples as float, True if they reach the end of the soundtrack)"""
        a, b = int(start * SAMPLE_RATE), int((start + seconds) * SAMPLE_RATE)
        with self._changed:
            self._changed.wait_for(lambda: self._samples >= b or self._done or self.closed)
            if len(self._blocks) > 1:
                self._blocks = [np.concatenate(self._blocks)]
            audio = self._blocks[0][a:b] if self._blocks else np.zeros(0, np.int16)
            return audio.astype(np.float32) / 32768.0, self._done and self._samples <= b

    def units(self, start, until):
        """Yield the units from `start` on, then {"upto": seconds} after every stretch of
        soundtrack, and {"end": true} at the end of the video. Stops after `until`."""
        pos, tense, first = max(0.0, start), None, True
        while pos < until and not self.closed:
            window = next((w for w in self._windows if w[0] - 0.05 <= pos < w[1] - 0.05), None)
            if window is None:
                window = self._transcribe(pos)
                self._windows.append(window)
            _, following, clauses, last = window
            for clause in clauses:
                if clause[-1][2] <= pos:
                    continue
                if not first and clause[0][1] < pos - 0.05:      # partly in the window before
                    clause = [w for w in clause if w[1] >= pos - 0.05]
                if clause:
                    unit = make_unit(clause, tense)
                    tense = unit["tense"]
                    yield unit
            yield {"upto": round(following, 2)}
            pos, first = following, False
            if last:
                yield {"end": True}
                return

    def _transcribe(self, pos):
        audio, last = self.read(pos, WINDOW)
        words = [(w, a + pos, b + pos) for w, a, b in recognizer.words(audio)] if len(audio) > SAMPLE_RATE // 5 else []
        clauses, rest = split_units(words)
        following = pos + len(audio) / SAMPLE_RATE
        if rest and not last and clauses:
            following = max(pos + 1.0, rest[0][1] - 0.15)        # read the unfinished clause again, whole
        elif rest:
            clauses.append(rest)
        return pos, following, clauses, last

    def close(self):
        self.closed = True
        with self._changed:
            self._changed.notify_all()
            self._blocks = []


# ------------------------------------------------------------------ live sound
class LiveSession:
    """Sound that is still being spoken. feed() takes the newest piece and returns what became clear."""

    QUIET = 0.7          # seconds without speech that end a clause at once
    SETTLED = 2.5        # a word this many seconds old is not going to change any more

    def __init__(self):
        self.audio = np.zeros(0, np.float32)
        self.offset = 0.0                # time of the first sample still in the buffer
        self.previous = []               # words of the last reading that are not signed yet
        self.tense = None                # of the last clause
        self.used = time.monotonic()
        self.lock = threading.Lock()

    @property
    def now(self):
        return self.offset + len(self.audio) / SAMPLE_RATE

    def feed(self, pcm16, final=False):
        """-> {"units": new clauses, "partial": words heard but not finished, "now": seconds of sound so far}"""
        if len(pcm16) % 2:
            raise ValueError("expected 16-bit PCM audio")
        with self.lock:
            self.used = time.monotonic()
            self.audio = np.concatenate([self.audio, np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0])
            cut = self._breaks_off(final)
            words = ([(w, a + self.offset, b + self.offset) for w, a, b in recognizer.words(self.audio, cut)]
                     if len(self.audio) else [])
            if not words:
                self._forget(self.now - 1.0)             # nothing but silence or music
                self.previous = []
                return {"units": [], "partial": "", "now": round(self.now, 2)}
            finished = final or self.now - words[-1][2] >= self.QUIET
            sure = len(words) if finished else self._agreed(words)
            clauses, rest = split_units(words[:sure], long_clause=7, max_clause=12)
            if rest and (finished or (sure < len(words) and ends_sentence(rest[-1][0]))):
                clauses.append(rest)
            taken = sum(len(c) for c in clauses)
            if finished and cut is not None:
                self._forget(self.now)                   # all that is left is half a word
            elif taken:
                # the next word may be in there already, just not understood yet
                following = words[taken][1] if taken < len(words) else min(self.now, words[-1][2] + 0.4)
                self._forget(self._quietest(clauses[-1][-1][2], following))
            self.previous = words[taken:]
            units = []
            for clause in clauses:
                units.append(make_unit(clause, self.tense))
                self.tense = units[-1]["tense"]
            return {"units": units, "now": round(self.now, 2), "partial": "".join(w[0] for w in self.previous).strip()}

    def _agreed(self, words):
        """How many words from the start can be trusted: the same as in the last reading, or old enough."""
        n = 0
        for new, old in zip(words, self.previous):
            if plain(new[0]) != plain(old[0]) or abs(new[1] - old[1]) > 0.8:
                break
            n += 1
        return max(n, sum(w[2] < self.now - self.SETTLED for w in words))

    def _breaks_off(self, final):
        """When the sound stopped in the middle of speech, if it did, because the viewer paused the video or
        the sharing. Somebody who stops talking gets quiet first, and a room is never completely silent."""
        heard = np.flatnonzero(self.audio)
        end = int(heard[-1]) + 1 if len(heard) else 0
        if not end or not (final or len(self.audio) - end >= SAMPLE_RATE // 5):
            return None
        last, whole = (np.sqrt(np.mean(self.audio[a:end] ** 2)) for a in (max(0, end - SAMPLE_RATE // 20), 0))
        return end / SAMPLE_RATE if last > 0.3 * whole else None

    def _quietest(self, start, end, step=0.03):
        """The quietest moment between two words, where the sound can be cut without cutting into one."""
        a, n = max(0, int((start - self.offset) * SAMPLE_RATE)), int(step * SAMPLE_RATE)
        sound = self.audio[a:max(a, int((end - self.offset) * SAMPLE_RATE))]
        pieces = sound[:len(sound) // n * n].reshape(-1, n)
        if len(pieces) < 3:
            return (start + end) / 2
        loudness = np.convolve((pieces ** 2).mean(axis=1), np.ones(3), "same")[1:-1]
        return self.offset + (a + (int(np.argmin(loudness)) + 1.5) * n) / SAMPLE_RATE

    def _forget(self, until):
        n = min(len(self.audio), max(0, round((until - self.offset) * SAMPLE_RATE)))
        self.audio = self.audio[n:]
        self.offset += n / SAMPLE_RATE


# ------------------------------------------------------------------ what is open
class Interpreter:
    """The open videos and the live sessions."""

    OPEN = 3             # videos, in as many tabs; one hour of soundtrack takes 115 MB
    IDLE = 120           # seconds after which a silent live session is dropped

    def __init__(self):
        self.media = {}
        self.sessions = {}
        self._lock = threading.Lock()

    def open(self, path, delete=False):
        media = Media(path, delete)
        with self._lock:
            self.media[media.id] = media
            oldest = list(self.media)[:-self.OPEN]
        for media_id in oldest:
            self.close(media_id)
        try:
            media.wait_until_readable()
        except ValueError:
            self.close(media.id)
            raise
        return media

    def find(self, media_id):
        media = self.media.get(media_id)
        if media is None:
            raise KeyError("This video is no longer open. Open it again to see its signs.")
        return media

    def close(self, media_id):
        with self._lock:
            media = self.media.pop(media_id, None)
        if media:
            media.close()

    def feed(self, session_id, pcm16, final=False):
        now = time.monotonic()
        with self._lock:
            for key in [k for k, s in self.sessions.items() if now - s.used > self.IDLE]:
                del self.sessions[key]
            session = self.sessions.setdefault(session_id, LiveSession())
            if final:
                del self.sessions[session_id]
        return session.feed(pcm16, final)


interpreter = Interpreter()
