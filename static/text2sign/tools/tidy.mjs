// The trackers sometimes find a hand where there is none, or lose one. Take out
// glimpses of a hand and what is not part of the sign, and hold a very short
// sign for long enough to be read.
const GLIMPSE = 3;                        // frames: a hand seen for less, on its own, is a mistake
const APART = 6;                          // frames without any hand between two different things
const SHORTEST = 0.5;                     // s

// The stretches in which a list has something: [first, last]
function runs(list) {
  const out = [];
  list.forEach((x, k) => {
    if (!x) return;
    if (out.at(-1)?.[1] === k - 1) out.at(-1)[1] = k;
    else out.push([k, k]);
  });
  return out;
}

function withoutGlimpses(frames) {
  if (!frames) return null;
  const out = [...frames], all = runs(frames);
  all.forEach(([a, b], i) => {
    const before = a - (all[i - 1]?.[1] ?? -Infinity), after = (all[i + 1]?.[0] ?? Infinity) - b;
    if (b - a + 1 < GLIMPSE && Math.min(before, after) > GLIMPSE) out.fill(null, a, b + 1);
  });
  return out.some(Boolean) ? out : null;
}

// {r, l, fps} -> the same with both hands cut to the sign itself
export function tidy(clip) {
  const r = withoutGlimpses(clip.r), l = withoutGlimpses(clip.l);
  const parts = [];
  for (const [a, b] of runs(Array.from({ length: clip.r.length }, (_, k) => r?.[k] || l?.[k]))) {
    const last = parts.at(-1);
    if (last && a - last.b <= APART) { last.b = b; last.seen += b - a + 1; } else parts.push({ a, b, seen: b - a + 1 });
  }
  const sign = parts.reduce((x, y) => (y.seen > x.seen ? y : x));
  const cut = (frames) => {
    const out = frames?.slice(sign.a, sign.b + 1);
    if (!out?.some(Boolean)) return null;
    while (out.length - 1 < SHORTEST * clip.fps) out.push(out.at(-1));
    return out;
  };
  return { ...clip, r: cut(r), l: cut(l) };
}
