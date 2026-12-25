// Keeps the avatar in time with somebody who is talking.
//
// Speech arrives as units: a clause with its start and end in the video (in
// seconds) and its signs. A sign takes longer to make than a word takes to say,
// so for every clause the signer works out how much time there is before it
// would fall behind, and then
//   1. signs at a relaxed speed if everything fits,
//   2. signs faster, up to the speed of a fluent signer,
//   3. and if that is not enough leaves out the signs that carry the least
//      meaning for the time they take, as human interpreters do. Signs that
//      belong together, such as the parts of a number, stay or go together.
// With `everyWord` nothing is left out. The player slows the video down instead.
//
// No DOM in here: tools/simulate.mjs runs it in node against real transcripts.

// Speed 1 is careful dictionary signing, a little over one sign per second.
// Fluent signers make about 2.3 signs per second (Bellugi & Fischer 1972).
export const RELAXED = 1.25;
export const FASTEST = 2.1;
const SPELL = 1.25;          // letters of a fingerspelled word run faster than signs
const LEAD = 0.25;           // s: hands start moving just before the clause does
const LAG = 0.9;             // s: a clause may end this much after the speaker
const PATIENCE = 3;          // s: longest use of a pause after a clause to finish it
const AHEAD = 200;           // ms: plan the next clause while the last sign is still moving
const HOLD = 350;            // ms: hands stay up this long before they rest
const NEEDED = 9;            // weight from which a sign is never left out: negation, question words
// Live speech: a clause can only be signed once it was said and understood.
const DELAY = 2.5;           // s: a usual wait for that; anything beyond has to be caught up
const CATCH_UP = 0.2;        // every second beyond it shortens the time for a clause by this share
const GIVE_UP = 12;          // s: older clauses are left to the captions

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

// Choose the signs and the speed for a budget in ms. cost(sign) = ms at speed 1.
export function fit(signs, budget, cost, everyWord = false) {
  let groups = [];
  signs.forEach((sign, i) => {
    if (!sign.joined || !i) groups.push({ at: [], value: 0, cost: 0, needed: false });
    const g = groups[groups.length - 1];
    g.at.push(i);
    g.value += sign.weight ** 1.5;                             // one noun says more than two little words
    g.cost += cost(sign);
    g.needed ||= sign.weight >= NEEDED;
  });
  const time = (list) => list.reduce((sum, g) => sum + g.cost, 0);
  if (!everyWord && time(groups) > budget * FASTEST) {
    const needed = groups.filter((g) => g.needed), others = groups.filter((g) => !g.needed);
    const kept = [...needed, ...mostValuable(others, budget * FASTEST - time(needed))];
    // of every clause at least the most important sign
    groups = kept.length ? kept : [others.reduce((a, b) => (b.value > a.value ? b : a))];
  }
  const total = time(groups);
  const kept = new Set(groups.flatMap((g) => g.at));
  return { keep: signs.map((_, i) => kept.has(i)), speed: clamp(total / Math.max(budget, 1), RELAXED, FASTEST), total };
}

// The choice that says the most in the time there is (a knapsack in steps of 20 ms).
function mostValuable(groups, time) {
  const size = Math.max(0, Math.floor(time / 20));
  const best = Array.from({ length: size + 1 }, () => ({ value: 0, picked: [] }));
  for (const g of groups) {
    const cost = Math.ceil(g.cost / 20);
    for (let s = size; s >= cost; s--) {
      const value = best[s - cost].value + g.value;
      if (value > best[s].value) best[s] = { value, picked: [...best[s - cost].picked, g] };
    }
  }
  return best[size].picked;
}

export class LiveSigner {
  // live: the speech is happening now, so clauses arrive only after they were said
  constructor(timeline, { live = false, everyWord = false } = {}) {
    this.tl = timeline;
    this.live = live;
    this.everyWord = everyWord;
    this.t = 0;                    // ms on the timeline
    this.end = 0;                  // when the hands are free again
    this.queue = [];
    this.current = null;
    this.stats = { signed: 0, spelled: 0, left: 0 };
    this.tl.begin();
    this.resting = true;
  }

  cost(sign) {
    return this.tl.measure(sign) / (sign.kind === 'fs' ? SPELL : 1);
  }

  push(unit) { this.queue.push(unit); }

  get busy() { return this.queue.length > 0 || this.t < this.end + HOLD; }

  // The viewer jumped to another place: drop everything and lower the hands.
  clear() {
    this.queue = [];
    this.current = null;
    this.tl.cut(this.t);
    this.end = this.t;
    this.rest();
  }

  rest() {
    this.tl.hold(this.t);
    this.tl.goRest('r', this.t, 450);
    this.tl.goRest('l', this.t, 450);
    this.resting = true;
  }

  // now: position in the video (s), dt: ms since the last call, rate: speed the video plays at
  tick(now, dt, rate = 1) {
    this.t += dt;
    while (this.queue.length && this.end - this.t <= AHEAD && this.queue[0].t0 - LEAD * rate <= now) {
      const unit = this.queue.shift();
      if (unit.t1 < now - (this.live ? GIVE_UP : LAG)) {    // long over, or the viewer jumped past it
        this.stats.left += unit.signs.length;
        continue;
      }
      if (unit.signs.length) this.start(unit, now, rate);
    }
    if (!this.resting && this.t > this.end + HOLD) this.rest();
    this.tl.prune(this.t - 1500);
  }

  // Milliseconds for this clause before the avatar is too far behind.
  budget(unit, now, rate, wait) {
    const spoken = unit.t1 - unit.t0;
    if (this.live) {
      // the next clause arrives about as long after this one as it takes to say it
      const late = Math.max(0, now + wait / 1000 - unit.t1 - DELAY);
      return Math.max(1000 * spoken * clamp(1.1 - CATCH_UP * late, 0.35, 1.1), 500);
    }
    const next = this.queue[0] ? this.queue[0].t0 - LEAD : Infinity;
    const time = Math.min(Math.max(unit.t1, next), unit.t1 + PATIENCE) + LAG - now;
    return Math.max((time / rate) * 1000 - wait, (0.4 * spoken * 1000) / rate, 300);
  }

  start(unit, now, rate) {
    const begin = Math.max(this.end, this.t);
    const budget = this.budget(unit, now, rate, begin - this.t);
    const { keep, speed, total } = fit(unit.signs, budget, (s) => this.cost(s), this.everyWord);
    if (this.resting) this.tl.cut(this.t);                  // they may still be on their way down
    this.tl.hold(this.t);
    const spans = {};
    let t = begin;
    unit.signs.forEach((sign, i) => {
      if (!keep[i]) { this.stats.left++; return; }
      t = this.tl.lay(sign, i, t, sign.kind === 'fs' ? speed * SPELL : speed);
      const seg = this.tl.segments[this.tl.segments.length - 1];
      seg.unit = unit;
      for (const type of sign.nmm || []) (spans[type] ??= { type, t0: seg.t0 }).t1 = seg.t1;
      this.stats[sign.kind === 'fs' ? 'spelled' : 'signed']++;
    });
    this.tl.nmm.push(...Object.values(spans));
    this.end = t;
    this.resting = false;
    this.current = { unit, keep, speed, begin, end: t,
      // how much slower the video must play for this clause to be signed in full
      stretch: clamp((budget / 1000) / (total / speed / 1000), 0.4, 1) };
    unit.keep = keep;
    unit.speed = speed;
    this.onstart?.(this.current);
  }

  // Seconds of video between what is being said and what is being signed.
  behind(now) {
    const c = this.current;
    if (!c || this.t > this.end) return 0;
    const done = clamp((this.t - c.begin) / Math.max(c.end - c.begin, 1), 0, 1);
    return Math.max(0, now - (c.unit.t0 + done * (c.unit.t1 - c.unit.t0)));
  }

  // True if the next clause has begun while the hands are still busy with the last one.
  late(now) {
    return this.queue.length > 0 && this.queue[0].t0 <= now && this.end - this.t > AHEAD;
  }
}
