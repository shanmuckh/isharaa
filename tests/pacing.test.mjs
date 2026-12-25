// How the avatar keeps up with a speaker (static/watch/pacing.js).
//   node --test tests/pacing.test.mjs        (also run by tests/test_browser_code.py)
import test from 'node:test';
import assert from 'node:assert/strict';
import { FASTEST, LiveSigner, RELAXED, fit } from '../static/watch/pacing.js';

const NOT = 10, WHAT = 9, NUMBER = 7, NOUN = 6, PRONOUN = 3, LITTLE = 2;
const sign = (gloss, weight, ms = 600, joined = false) => ({ kind: 'sign', gloss, weight, ms, joined });
const cost = (s) => s.ms;
const kept = (signs, budget, everyWord) => {
  const { keep } = fit(signs, budget, cost, everyWord);
  return signs.filter((_, i) => keep[i]).map((s) => s.gloss).join(' ');
};

test('with enough time everything is signed, at a relaxed speed', () => {
  const signs = [sign('EARTH', NOUN), sign('ABOUT', LITTLE), sign('WARM', NOUN)];
  assert.equal(kept(signs, 5000), 'EARTH ABOUT WARM');
  assert.equal(fit(signs, 5000, cost).speed, RELAXED);
});

test('it gets faster before anything is left out', () => {
  const signs = [sign('EARTH', NOUN), sign('ABOUT', LITTLE), sign('WARM', NOUN)];
  const { keep, speed } = fit(signs, 1000, cost);
  assert.ok(keep.every(Boolean));
  assert.ok(speed > RELAXED && speed <= FASTEST);
});

test('the signs that carry the least meaning go first', () => {
  const signs = [sign('WE', PRONOUN), sign('EARTH', NOUN), sign('ABOUT', LITTLE), sign('WARM', NOUN)];
  assert.equal(kept(signs, 600), 'EARTH WARM');
});

test('a short sign does not push out an important one', () => {
  const signs = [sign('FIFTEEN', NUMBER, 500), sign('TEMPERATURE', NOUN, 900), sign('C', 4, 300)];
  assert.equal(kept(signs, 700), 'FIFTEEN TEMPERATURE');
});

test('the parts of a number are signed together or not at all', () => {
  const signs = [sign('PLACE', NOUN), sign('TWO', NUMBER), sign('THOUSAND', NUMBER, 600, true), sign('TIME', NOUN)];
  for (let budget = 0; budget < 2000; budget += 50) {
    const { keep } = fit(signs, budget, cost);
    assert.equal(keep[1], keep[2], `with ${budget} ms`);
    assert.ok(keep.some(Boolean), 'something of every clause is signed');
  }
});

test('negations and question words are never left out', () => {
  const signs = [sign('WE', PRONOUN), sign('NOT', NOT), sign('KNOW', NOUN, 600, true), sign('WHAT', WHAT)];
  assert.equal(kept(signs, 0), 'NOT KNOW WHAT');
});

test('"every word" leaves nothing out', () => {
  const signs = [sign('WE', PRONOUN), sign('EARTH', NOUN), sign('ABOUT', LITTLE)];
  assert.equal(kept(signs, 0, true), 'WE EARTH ABOUT');
});

test('a clause without signs is no problem', () => assert.deepEqual(fit([], 1000, cost).keep, []));

// A timeline that only keeps the time.
const timeline = () => ({
  segments: [], nmm: [], begin() {}, hold() {}, cut() {}, goRest() {}, prune() {},
  measure: (s) => s.ms,
  lay(s, idx, t, speed) { this.segments.push({ idx, t0: t, t1: t + s.ms / speed }); return t + s.ms / speed; },
});

// Somebody who talks without a pause: a clause of 5 signs every 2 seconds, which is more than anyone can sign.
function talk(options, { minutes = 2, wait = 0 } = {}) {
  const signer = new LiveSigner(timeline(), options), behind = [];
  const units = Array.from({ length: minutes * 30 }, (_, k) => ({
    t0: 2 * k, t1: 2 * k + 1.9, signs: [NOUN, LITTLE, NOUN, PRONOUN, NOUN].map((w, i) => sign(`S${i}`, w, 900)),
  }));
  for (let now = 0; now < minutes * 60; now += 1 / 60) {
    while (units.length && (!options.live || units[0].t1 + wait <= now)) signer.push(units.shift());
    signer.tick(now, 1000 / 60);
    if (now > 10) behind.push(signer.behind(now));
  }
  return { signer, worst: Math.max(...behind) };
}

test('it stays close to somebody who never stops talking', () => {
  const file = talk({}), live = talk({ live: true }, { wait: 1.5 });
  assert.ok(file.worst < 4, `a video file: ${file.worst.toFixed(1)} s behind`);
  assert.ok(live.worst < 9, `live sound: ${live.worst.toFixed(1)} s behind`);
  for (const { signer } of [file, live]) assert.ok(signer.stats.signed > signer.stats.left, 'most of it is signed');
});

test('it is busy until the last clause is signed', () => {
  const signer = new LiveSigner(timeline(), { live: true });
  signer.push({ t0: 0, t1: 1, signs: [sign('GOODBYE', NOUN, 1000)] });
  assert.ok(signer.busy);
  for (let k = 0; k < 120; k++) signer.tick(1.5, 1000 / 60);
  assert.ok(!signer.busy);
});
