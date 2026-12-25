"""Teach the avatar new words from WLASL: one real signer's performance per word.

    uv run python src/signs/wlasl_signs.py download              # about 2.4 GB of short clips
    uv run --no-project --with mediapipe python src/signs/wlasl_signs.py track
    uv run python src/signs/wlasl_signs.py choose                # the most typical clip of each word
    uv run --no-project --with mediapipe python src/signs/wlasl_signs.py track-chosen
    uv run python src/signs/wlasl_signs.py export                # -> data/wlasl_signs/motion_points.json
    node static/text2sign/tools/retarget.mjs data/wlasl_signs/motion_points.json src/text2sign/data/clips_wlasl.json

WLASL (Li et al., WACV 2020) has 2,000 English words with several clips each,
for academic, non-commercial use under the C-UDA. Only words the avatar cannot
sign yet are used. Clips of one word can show different signs (regional
variants, two meanings), so every candidate is tracked quickly at 10 fps and
the one most like the others is kept. That clip is tracked again at its
full frame rate, cut to the part where the sign is made, and converted to the
avatar's world frame exactly like export_motion.py does for ASL Citizen.
"""

import collections
import glob
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

DATA = os.path.join(ROOT, "data", "wlasl_signs")
CLIPS = os.path.join(DATA, "clips")
META_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
HF = "https://huggingface.co/{}datasets/Voxel51/WLASL/{}"
CLIPS_PER_WORD = 4
BATCH, WORKERS = 120, 3
# studio recordings first; every source shows the same person signing one word
SOURCES = ["signingsavvy", "asldeafined", "signschool", "aslsignbank", "spreadthesign",
           "startasl", "aslbrick", "elementalasl", "aslsearch"]
# matched to an existing sign only through their ending, but a different sign
OWN_SIGN = {"people", "left", "bowling", "willing"}
# signed by spelling them (often shortened); the avatar's own alphabet is clearer than a tracked one
SPELLED = set("abcdefghijklmnopqrstuvwxyz") | {"tv", "dvd", "january", "february", "april", "june", "july", "august",
                                               "september", "october", "november", "december"}
# sources whose camera does not face the signer, or with small pictures: used when nothing better agrees
ANGLED = {"signschool": 0.35, "aslsearch": 0.2, "startasl": 0.1, "aslbrick": 0.1, "elementalasl": 0.1}
# clips that run from the first pose of the sign to the last; in the others the hands start and end at rest
TRIMMED = {"signingsavvy"}

FPS = 15                 # frame rate of the exported motion
COARSE_FPS = 10          # frame rate of the first tracking pass
SHOULDER_W, SHOULDER_Y, NOSE_Y = 0.35, 1.425, 1.635      # avatar body (m), see avatar.js
RESTS = 1.15             # shoulder widths below the shoulders; a hand lower than this is resting
SHORTEST = 0.5           # s; the last pose of a shorter sign is held, or nobody could read it


# ---------------------------------------------------------------- download
def read_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r), r.headers


def remote_clips():
    """video id -> (path, size) for every clip in the Hugging Face copy."""
    url, out = HF.format("api/", "tree/main?recursive=true&limit=1000"), {}
    while url:
        page, headers = read_json(url)
        out.update({os.path.basename(f["path"])[:-4]: (f["path"], f["size"]) for f in page if f["path"].endswith(".mp4")})
        link = headers.get("Link", "")
        url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
    return out


def new_words(glosses):
    """WLASL words with no hand-made or ASL Citizen sign."""
    from text2sign import clip_signs, load_json
    known = {w.lower() for e in {**load_json("lexicon.json")["signs"], **clip_signs("clips.json")}.values() for w in e["words"]}
    from text2sign.translator import lemma_candidates
    return [g for g in glosses if g in OWN_SIGN or not known & set(lemma_candidates(g))]


def pick_clips(instances, remote):
    """Up to CLIPS_PER_WORD clips: the main variant first, one per source before a second."""
    cands = sorted((i for i in instances if i["video_id"] in remote),
                   key=lambda i: (i["variation_id"] != 0, remote[i["video_id"]][1] > 1_500_000, SOURCES.index(i["source"])))
    chosen, per_source = [], collections.Counter()
    for limit in (1, 2, len(cands)):
        for i in cands:
            if len(chosen) < CLIPS_PER_WORD and i not in chosen and per_source[i["source"]] < limit:
                chosen.append(i)
                per_source[i["source"]] += 1
    return chosen


def download():
    os.makedirs(CLIPS, exist_ok=True)
    meta, _ = read_json(META_URL)
    remote = remote_clips()
    instances = {g["gloss"]: g["instances"] for g in meta}
    items = [{"word": w, "id": i["video_id"], "path": remote[i["video_id"]][0], "size": remote[i["video_id"]][1], "source": i["source"]}
             for w in new_words(list(instances)) for i in pick_clips(instances[w], remote)]
    with open(os.path.join(DATA, "items.json"), "w") as f:
        json.dump(items, f)

    def complete(it):
        path = clip_path(it["id"])
        return os.path.exists(path) and os.path.getsize(path) == it["size"]

    def fetch(it):
        for attempt in range(6):
            if complete(it):
                return True
            try:
                with urllib.request.urlopen(HF.format("", "resolve/main/" + it["path"]), timeout=60) as r, \
                        open(clip_path(it["id"]) + ".part", "wb") as f:
                    f.write(r.read())
                os.replace(clip_path(it["id"]) + ".part", clip_path(it["id"]))
            except (OSError, urllib.error.URLError) as e:
                time.sleep(45 if getattr(e, "code", 0) == 429 else 1 + 2 * attempt)
        return complete(it)

    print(f"{len(items)} clips of {len({i['word'] for i in items})} words, {sum(i['size'] for i in items) / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(12) as pool:
        ok = list(pool.map(fetch, items))
    print(f"{sum(ok)} of {len(items)} clips ready" + ("" if all(ok) else "; run the command again for the rest"))


def clip_path(video_id):
    return os.path.join(CLIPS, video_id + ".mp4")


def load_items():
    with open(os.path.join(DATA, "items.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------- tracking (MediaPipe environment)
def make_trackers(delegate):
    """delegate: GPU (over twice as fast) or CPU"""
    from mediapipe.tasks.python import BaseOptions, vision
    models = os.path.join(ROOT, "static", "vendor", "mediapipe", "models")

    def base(name):
        return BaseOptions(model_asset_path=os.path.join(models, name), delegate=BaseOptions.Delegate[delegate])
    mode = vision.RunningMode.VIDEO
    return (vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=base("pose_landmarker_lite.task"), running_mode=mode, num_poses=1)),
            vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=base("hand_landmarker.task"), running_mode=mode, num_hands=2)))


def track_clip(path, trackers, clock, fps_target=None):
    """-> landmarks (T, 75, 3) like video_landmarks.py, frames per second, height / width, clock"""
    import cv2
    import mediapipe as mp
    pose, hands = trackers
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 < fps < 121 else 25.0
    step = max(1, round(fps / fps_target)) if fps_target else 1
    frames, aspect, n = [], 1.0, 0
    while cap.grab():
        n += 1
        if (n - 1) % step:
            continue
        ok, img = cap.retrieve()
        if not ok:
            break
        aspect = img.shape[0] / img.shape[1]
        shrink = 480 / max(img.shape[:2])
        if shrink < 1:
            img = cv2.resize(img, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        t = clock + int(1000 * n / fps)
        body = pose.detect_for_video(image, t).pose_landmarks
        found = hands.detect_for_video(image, t).hand_landmarks
        raw = np.zeros((75, 3), np.float32)
        if body:
            raw[:33] = [(q.x, q.y, q.z) for q in body[0]]
            pts = [np.array([(q.x, q.y, q.z) for q in lm], np.float32) for lm in found]
            # each hand belongs to the nearest wrist of the body (15 left, 16 right)
            cost = [[np.hypot(p[0, 0] - raw[k, 0], (p[0, 1] - raw[k, 1]) * aspect) for k in (15, 16)] for p in pts]
            if len(pts) == 2:
                slots = (0, 1) if cost[0][0] + cost[1][1] <= cost[0][1] + cost[1][0] else (1, 0)
            else:
                slots = [int(c[1] < c[0]) for c in cost]
            for p, s in zip(pts, slots):
                raw[33 + 21 * s: 54 + 21 * s] = p
        frames.append(raw)
    cap.release()
    return (np.stack(frames) if frames else np.zeros((0, 75, 3), np.float32)), fps / step, aspect, clock + int(1000 * (n + 30) / fps)


def track(chosen):
    """Track all clips, or the chosen ones at full frame rate, in batches of
    BATCH. Each batch runs in a fresh process, because MediaPipe never frees
    its GPU buffers and macOS stops it after a few thousand frames. Only clips
    that are in no finished batch are tracked, so a run can be interrupted."""
    kind = "full" if chosen else "coarse"
    ids = list(json.load(open(os.path.join(DATA, "chosen.json"))).values()) if chosen else [i["id"] for i in load_items()]
    size = BATCH // 3 if chosen else BATCH
    have, first = set(), 0
    for path in glob.glob(os.path.join(DATA, f"{kind}_[0-9][0-9][0-9].npz")):
        first = max(first, int(path[-7:-4]) + 1)
        with np.load(path) as z:
            have.update(z.files)
    todo = [i for i in ids if i not in have]
    jobs = [(os.path.join(DATA, f"{kind}_{first + k // size:03d}.npz"), todo[k:k + size]) for k in range(0, len(todo), size)]
    t0, done = time.time(), [0]

    def run(job):
        for delegate in ("GPU", "GPU", "CPU"):
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "track-batch", kind, delegate, job[0]],
                               input="\n".join(job[1]), text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if r.returncode == 0:
                break
        done[0] += 1
        print(f"batch {done[0]}/{len(jobs)} {'done' if r.returncode == 0 else 'FAILED'}, {time.time() - t0:.0f} s", flush=True)
        return r.returncode == 0

    with ThreadPoolExecutor(WORKERS) as pool:
        ok = list(pool.map(run, jobs))
    if not all(ok):
        sys.exit(f"{ok.count(False)} batches failed; run the command again to retry them")
    print(f"{len(todo)} clips tracked, {len(ids) - len(todo)} were done before")


def track_batch(kind, delegate, out):
    trackers, clock, arrays = make_trackers(delegate), 0, {}
    for vid in sys.stdin.read().split():
        seq, fps, aspect, clock = track_clip(clip_path(vid), trackers, clock, COARSE_FPS if kind == "coarse" else None)
        arrays[vid] = seq.astype(np.float32)
        arrays[vid + ":info"] = np.array([fps, aspect], np.float32)
    np.savez(out + ".part.npz", **arrays)
    os.replace(out + ".part.npz", out)


def load_tracks(kind):
    tracks = {}
    for path in glob.glob(os.path.join(DATA, f"{kind}_[0-9][0-9][0-9].npz")):
        with np.load(path) as z:
            for k in z.files:
                if ":" not in k:
                    tracks[k] = (z[k], float(z[k + ":info"][0]), float(z[k + ":info"][1]))
    return tracks


# ---------------------------------------------------------------- cleaning
HANDS = {"r": slice(54, 75), "l": slice(33, 54)}      # after body_frame() the dominant hand is "r"
WRISTS = {"r": 16, "l": 15}
GAP = 0.25               # s; a hand hidden for no longer than this is interpolated
LONG_GAP = 1.0           # s; up to here a raised hand follows the wrist seen by the body tracker


def in_view(seq, side):
    return np.abs(seq[:, HANDS[side], :2]).sum((1, 2)) > 0


def body_frame(seq, aspect):
    """Raw landmarks -> shoulder-centred, shoulder-width units, with square
    pixels and the dominant hand on the right. None if nobody is in view."""
    from signs.features import dominant_is_left, mirror, normalize_raw
    seq = seq.copy()
    seq[..., 1] *= aspect
    seen = np.linalg.norm(seq[:, 11] - seq[:, 12], axis=-1) > 1e-6
    if len(seq) < 5 or seen.mean() < 0.5:
        return None
    unseen_hand = {side: np.abs(seq[:, s]).sum((1, 2)) == 0 for side, s in HANDS.items()}
    for k in range(33):                                  # carry the body over frames where it was lost
        for d in range(3):
            seq[:, k, d] = np.interp(np.arange(len(seq)), np.flatnonzero(seen), seq[seen, k, d])
    for k in (11, 12):                                   # tracked shoulders jitter; real ones stay put
        seq[:, k] = np.median(seq[:, k], axis=0)
    seq = normalize_raw(seq)
    for side, s in HANDS.items():
        seq[unseen_hand[side], s] = 0
    return mirror(seq) if dominant_is_left(seq) else seq


def drop_doubles(seq):
    """Sometimes one hand is reported twice, as left and right. Keep the one that belongs to its wrist."""
    r, l = (seq[:, HANDS[s], :2] for s in "rl")
    twice = in_view(seq, "r") & in_view(seq, "l") & (np.linalg.norm(r - l, axis=-1).mean(1) < 0.2)
    off = {s: np.linalg.norm(seq[:, HANDS[s]][:, 0, :2] - seq[:, WRISTS[s], :2], axis=-1) for s in "rl"}
    seq = seq.copy()
    seq[twice & (off["l"] > off["r"] + 0.3), HANDS["l"]] = 0
    seq[twice & (off["r"] > off["l"] + 0.3), HANDS["r"]] = 0
    return seq


def untangle(seq):
    """Hands are told apart by the nearest wrist of the body, which goes wrong
    when they cross or touch. Follow both hands outwards from the frame where
    they are furthest apart and swap them back where they changed places."""
    seq = seq.copy()
    seen = {s: in_view(seq, s) for s in "rl"}
    both = np.flatnonzero(seen["r"] & seen["l"])
    if len(both) < 3:
        return seq
    at = {s: seq[:, HANDS[s]][:, 0, :2].copy() for s in "rl"}
    start = both[np.argmax(at["l"][both, 0] - at["r"][both, 0])]
    for frames in (range(start + 1, len(seq)), range(start - 1, -1, -1)):
        last = {s: at[s][start] for s in "rl"}
        for t in frames:
            r, l = seen["r"][t], seen["l"][t]
            move = lambda now, before: np.linalg.norm(at[now][t] - last[before])
            if r and l:
                swap = move("r", "l") + move("l", "r") + 0.15 < move("r", "r") + move("l", "l")
            else:                        # one hand: only if it is clearly where the other one was
                side, other = ("r", "l") if r else ("l", "r")
                swap = (r or l) and move(side, other) < 0.12 and move(side, side) > 0.5
            if swap:
                seq[t, HANDS["r"]], seq[t, HANDS["l"]] = seq[t, HANDS["l"]].copy(), seq[t, HANDS["r"]].copy()
                at["r"][t], at["l"][t] = at["l"][t].copy(), at["r"][t].copy()
                seen["r"][t], seen["l"][t] = l, r
            for s in "rl":
                if seen[s][t]:
                    last[s] = at[s][t]
    return seq


def clean(seq, fps):
    """Repair one hand after the other: swapped hands, spikes, gaps, jitter.
    -> (sequence, {"r": usable per frame, "l": ...})"""
    from signs.export_motion import despike, smooth
    seq, usable, k = untangle(drop_doubles(seq)), {}, max(1, round(0.05 * fps))
    for side, hand in HANDS.items():
        seen = in_view(seq, side)
        if seen.sum() < 3:
            seen[:] = False
        pts, known, idx = despike(seq[:, hand], seen, jump=0.25), seen.copy(), np.flatnonzero(seen)
        body = smooth(seq[:, WRISTS[side], None], np.ones(len(seq), bool), k)[:, 0]
        for t in np.flatnonzero(~seen) if len(idx) else ():
            i = np.searchsorted(idx, t)
            a, b = idx[max(i - 1, 0)], idx[min(i, len(idx) - 1)]        # the same frame at either end of the clip
            w = (t - a) / (b - a) if b > a else 0.0
            if 0 < i < len(idx) and b - a <= round(GAP * fps) + 1:
                pts[t] = pts[a] * (1 - w) + pts[b] * w
            elif min(abs(t - a), abs(b - t)) <= LONG_GAP * fps / 2 and body[t, 1] < RESTS:
                wrist = body[t] + (pts[a, 0] - body[a]) * (1 - w) + (pts[b, 0] - body[b]) * w
                pts[t] = wrist + (pts[a] - pts[a, 0]) * (1 - w) + (pts[b] - pts[b, 0]) * w
            else:
                continue
            known[t] = True
        seq[:, hand] = np.where(known[:, None, None], smooth(pts, known, k), 0)
        usable[side] = known
    return seq, usable


def wrist_path(seq, side):
    """Wrist position per frame: the hand tracker where it saw the hand, the body tracker elsewhere."""
    path = seq[:, WRISTS[side], :2].copy()
    seen = in_view(seq, side)
    path[seen] = seq[:, HANDS[side]][seen, 0, :2]
    return path


def stroke(seq, fps):
    """First and last frame of the sign itself, without raising and lowering
    the hands. In running signing those are replaced by the movement from one
    sign to the next."""
    n = len(seq)
    paths = [wrist_path(seq, side) for side in "rl"]
    height = np.min([p[:, 1] for p in paths], axis=0)            # the higher hand; y points down
    rest = max(np.median(height[:3]), np.median(height[-3:]))
    lift = rest - np.percentile(height, 10)
    if lift < 0.25:
        return 0, n - 1                                          # cut without a rest pose
    raised = np.flatnonzero(height < rest - 0.35 * lift)
    a, b = raised[0], raised[-1]
    speed = np.max([np.linalg.norm(np.gradient(p, axis=0), axis=1) for p in paths], axis=0) * fps
    speed = np.convolve(np.pad(speed, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    reach = max(2, round(0.45 * fps))

    def settle(i, step):
        """From the fast raise at i, walk inwards until the hand has slowed down."""
        window = [k for k in range(i - 2 * step, i + step * reach, step) if 0 <= k < n]
        peak = max(window[: len(window) // 2 + 1], key=lambda k: speed[k])
        k = peak
        while k + step in window and speed[k] > 0.4 * speed[peak]:
            k += step
        return k

    s, e = settle(a, 1), settle(b, -1)
    return (s, e) if e - s >= max(3, 0.2 * fps) else (a, b)


def drop_holds(seq, present, a, b, fps):
    """Shorten the still moments before and after the movement: dictionary
    signers hold a pose for the camera, running signing does not."""
    speed = np.zeros(len(seq))
    for side, hand in HANDS.items():
        for joint in (0, 8, 20):                         # wrist, index tip, little finger tip
            v = np.linalg.norm(np.gradient(seq[:, hand][:, joint, :2], axis=0), axis=1) * fps
            ok = present[side] & np.roll(present[side], 1) & np.roll(present[side], -1)
            speed = np.maximum(speed, np.where(ok, v, 0))
    moving = [t for t in range(a, b + 1) if speed[t] > 0.6]          # shoulder widths per second
    keep = round(0.12 * fps)
    if not moving:                                       # a sign without movement: a moment of it is enough
        mid, half = (a + b) // 2, round(0.18 * fps)
        return max(a, mid - half), min(b, mid + half)
    return max(a, moving[0] - keep), min(b, moving[-1] + keep)


def sign_window(seq, present, fps, source):
    """First and last frame of the sign as it is made in running signing."""
    a, b = (0, len(seq) - 1) if source in TRIMMED else stroke(seq, fps)
    return drop_holds(seq, present, a, b, fps)


def clip_features(core, usable, steps=20):
    """A sign in numbers, for comparing clips: how far each finger is bent, where
    the palm and the fingers point, and where the hand is, at 20 moments. This
    depends less on the camera angle than the outline of the hand does."""
    from signs.features import resample

    def unit(v):
        return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

    def dist(p, i, j):
        return np.linalg.norm(p[:, i] - p[:, j], axis=-1)
    parts = []
    for side in "rl":
        p, seen = core[:, HANDS[side]], usable[side].astype(np.float32)[:, None]
        size = dist(p, 0, 9) + 1e-6
        bend = [dist(p, k, k + 3) / (dist(p, k, k + 1) + dist(p, k + 1, k + 2) + dist(p, k + 2, k + 3) + 1e-6) for k in (5, 9, 13, 17)]
        bend += [dist(p, 4, 5) / size / 1.5, np.minimum(dist(p, 4, 8) / size, 1.5) / 1.5, dist(p, 8, 12) / size]
        fingers = unit(p[:, 9] - p[:, 0])
        palm = unit(np.cross(p[:, 5] - p[:, 17], fingers))
        parts += [np.stack(bend, 1) / 1.5 * seen, fingers * 0.36 * seen, palm * 0.36 * seen, p[:, 0, :2] * 1.2 * seen, seen * 0.5]
    return resample(np.concatenate(parts, 1)[:, None], steps)[:, 0]


def distances(a, b):
    """(N, T, F), (N, T, F) -> mean feature distance of each pair along its best time alignment."""
    cost = np.linalg.norm(a[:, :, None] - b[:, None], axis=-1)
    n = cost.shape[1]
    acc = np.full((len(a), n + 1, n + 1), np.inf)
    acc[:, 0, 0] = 0
    for i in range(n):
        for j in range(n):
            acc[:, i + 1, j + 1] = cost[:, i, j] + np.minimum(np.minimum(acc[:, i, j], acc[:, i, j + 1]), acc[:, i + 1, j])
    return acc[:, n, n] / (2 * n)


def candidates():
    """Every tracked clip that could be used: word, video id, source, features, share of
    frames with the hands accounted for, seconds."""
    tracks, out = load_tracks("coarse"), []
    for it in load_items():
        if it["id"] not in tracks or it["word"] in SPELLED:
            continue
        seq, fps, aspect = tracks[it["id"]]
        seq = body_frame(seq, aspect)
        if seq is None:
            continue
        in_sight = in_view(seq, "r")
        raised = seq[:, WRISTS["l"], 1] < 0.9 * RESTS
        seq, usable = clean(seq, fps)
        a, b = sign_window(seq, usable, fps, it["source"])
        if b - a < 2 or usable["r"][a:b + 1].mean() < 0.5:
            continue
        # share of the sign with both hands accounted for: the right one seen, the left one seen or down
        tracked = (in_sight & (in_view(seq, "l") | ~raised))[a:b + 1].mean()
        out.append({"word": it["word"], "id": it["id"], "source": it["source"], "tracked": float(tracked), "seconds": (b - a) / fps,
                    "features": clip_features(seq[a:b + 1], {s: usable[s][a:b + 1] for s in "rl"})})
    return out


def choose():
    """Keep, for each word, the clip most like the word's other clips, so that
    a rare variant or a wrong recording loses against the usual sign."""
    clips = candidates()
    words = collections.defaultdict(list)
    for k, c in enumerate(clips):
        words[c["word"]].append(k)
    feats = np.stack([c["features"] for c in clips])
    pairs = np.array([(a, b) for ks in words.values() for i, a in enumerate(ks) for b in ks[i + 1:]])
    same = distances(feats[pairs[:, 0]], feats[pairs[:, 1]])
    # how alike are clips of two different words? signers agree on a word if their clips are closer than 95% of those
    rng, names = np.random.default_rng(0), list(words)
    other = np.array([[rng.choice(words[names[w]]) for w in rng.choice(len(names), 2, replace=False)] for _ in range(4000)])
    limit = float(np.percentile(distances(feats[other[:, 0]], feats[other[:, 1]]), 5))
    near = collections.defaultdict(list)
    for (a, b), d in zip(pairs, same):
        near[a].append(d)
        near[b].append(d)

    def score(k):
        c = clips[k]
        alike = np.mean(sorted(near[k])[:2]) if near[k] else 2 * limit
        return alike / limit + 0.6 * (1 - c["tracked"]) + 0.2 * max(0, c["seconds"] - 1.5) + ANGLED.get(c["source"], 0)
    chosen = {w: clips[min(ks, key=score)]["id"] for w, ks in words.items()}
    with open(os.path.join(DATA, "chosen.json"), "w") as f:
        json.dump(chosen, f)
    agree = {clips[a]["word"] for (a, _), d in zip(pairs, same) if d <= limit}
    missing = sorted({i["word"] for i in load_items()} - set(chosen) - SPELLED)
    print(f"{len(chosen)} words chosen from {len(clips)} clips; for {len(agree)} of them the clips of two signers match closely")
    if missing:
        print(f"no usable clip: {' '.join(missing)}")


# ---------------------------------------------------------------- export
def uses_left(seq, present, a, b):
    """Is the other hand part of the sign, or just resting in view?"""
    seen = present["l"][a:b + 1]
    if seen.mean() < 0.35:
        return False
    height = seq[a:b + 1, HANDS["l"]][seen, 0, 1]                    # shoulder widths below the shoulders
    return np.median(height) < RESTS


def to_avatar(seq, side):
    """One hand of a cleaned clip -> (T, 21, 3) points in the avatar's world (m)."""
    from signs.export_motion import to_world
    pts = to_world(seq, HANDS[side], WRISTS[side])
    # People's heads sit at different heights above their shoulders. Move raised
    # hands along, so that a sign made at the nose is at the avatar's nose too.
    nose = np.median(-seq[:, 0, 1]) * SHOULDER_W                     # above the shoulders
    up = np.clip((pts[:, [0, 9], 1].mean(1) - SHOULDER_Y) / max(nose, 0.1), 0, 1)
    pts[..., 1] += (up * (NOSE_Y - SHOULDER_Y - nose))[:, None]
    return pts


def performance(track, source):
    """Tracked clip -> {"r": frames, "l": frames} at FPS, each frame 21 points or None; None if unusable."""
    seq, fps, aspect = track
    seq = body_frame(seq, aspect)
    if seq is None:
        return None
    seq, present = clean(seq, fps)
    a, b = sign_window(seq, present, fps, source)
    if present["r"][a:b + 1].mean() < 0.5:
        return None
    sides = "rl" if uses_left(seq, present, a, b) else "r"
    times = np.linspace(a, b, max(4, round((b - a) / fps * FPS) + 1))
    times = np.append(times, [b] * (round(SHORTEST * FPS) + 1 - len(times)))
    out = {"r": None, "l": None}
    for side in sides:
        pts, seen = to_avatar(seq, side), present[side]
        frames = []
        for x in times:
            i, j, w = int(x), min(int(x) + 1, len(seq) - 1), x - int(x)
            if seen[i] and seen[j]:
                frames.append(pts[i] * (1 - w) + pts[j] * w)
            else:
                frames.append(pts[i] if seen[i] else pts[j] if seen[j] else None)
        out[side] = [None if f is None else np.round(f, 4).tolist() for f in frames]
    return out


def sign_id(word):
    return word.upper().replace(" ", "-")


def export():
    tracks, items = load_tracks("full"), {it["id"]: it for it in load_items()}
    with open(os.path.join(DATA, "chosen.json")) as f:
        chosen = json.load(f)
    from text2sign import clip_signs, load_json
    known = {**load_json("lexicon.json")["signs"], **clip_signs("clips.json")}
    motion, unusable = {}, []
    for word, vid in chosen.items():
        done = performance(tracks[vid], items[vid]["source"]) if vid in tracks else None
        if done is None:
            unusable.append(word)
            continue
        if sign_id(word) in known:
            raise SystemExit(f"{word}: a sign called {sign_id(word)} exists already")
        motion[sign_id(word)] = {"word": word, "fps": FPS, "source": f"WLASL {vid} ({items[vid]['source']})", **done}
    out = os.path.join(DATA, "motion_points.json")
    with open(out, "w") as f:
        json.dump(motion, f)
    seconds = np.array([(len(m["r"]) - 1) / FPS for m in motion.values()])
    print(f"exported {len(motion)} signs, {np.median(seconds):.2f} s each (median, 95%: {np.percentile(seconds, 95):.2f} s), "
          f"{100 * np.mean([m['l'] is not None for m in motion.values()]):.0f}% with both hands -> {os.path.relpath(out, ROOT)}")
    if unusable:
        print(f"{len(unusable)} not usable (hand lost for too long): {' '.join(unusable)}")


def main():
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "download":
        download()
    elif cmd in ("track", "track-chosen"):
        track(cmd == "track-chosen")
    elif cmd == "track-batch":
        track_batch(*args)
    elif cmd == "choose":
        choose()
    elif cmd == "export":
        export()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
