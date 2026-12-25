// Plays real transcripts against the signer without a browser and reports how
// well it keeps up:
//
//   uv run python src/evaluate_watch.py talk.mp4 --out units.json [--live]
//   node static/watch/tools/simulate.mjs units.json [--every-word] [--rate 1] [--show]
//
// Clauses from a --live run reach the signer when they were really ready.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { execFileSync } from 'child_process';
import * as THREE from '../../vendor/three.module.min.js';
import { Hand, HandshapeLibrary } from '../../text2sign/avatar.js';
import { Timeline } from '../../text2sign/timeline.js';
import { LiveSigner } from '../pacing.js';

const args = process.argv.slice(2);
const option = (name) => { const i = args.indexOf(name); return i < 0 ? null : args[i + 1]; };
const everyWord = args.includes('--every-word');
const userRate = +(option('--rate') ?? 1);
const files = args.filter((a) => a.endsWith('.json'));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const data = JSON.parse(execFileSync('python3', ['-c',
  'import json,sys; sys.path.insert(0,"src"); from text2sign import sign_data; json.dump(sign_data(), sys.stdout)'],
{ cwd: root, maxBuffer: 1 << 28 }));
const lib = new HandshapeLibrary(data.handshapes), mat = new THREE.MeshBasicMaterial();
const lexicon = { signs: { ...data.lexicon.signs, ...data.captured } };
const pct = (list, p) => [...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(p * list.length))] ?? 0;

let failed = false;
for (const file of files) {
  const { units, duration } = JSON.parse(fs.readFileSync(file, 'utf8'));
  const tl = new Timeline(lib, lexicon, { r: new Hand(1, mat), l: new Hand(-1, mat) }, true);
  const live = units.some((u) => u.heard !== undefined);
  const signer = new LiveSigner(tl, { live, everyWord });
  const speeds = [], lags = [], jumps = [];
  const played = new Map();
  signer.onstart = (c) => { speeds.push(c.speed); played.set(c.unit.said, c.keep); };
  const waiting = units.map((u) => ({ ...u, said: u }));
  if (!live) waiting.splice(0).forEach((u) => signer.push(u));
  const dt = 1000 / 60;
  let now = 0, wall = 0, prev = null, keyframes = 0;
  while (now < duration + 8 && wall < duration * 6000) {
    while (waiting.length && waiting[0].heard <= now) signer.push(waiting.shift());
    const slow = everyWord && signer.current && signer.t < signer.end ? signer.current.stretch : 1;
    const rate = everyWord && signer.late(now) ? 0 : userRate * slow;
    now += (dt / 1000) * rate;
    wall += dt;
    signer.tick(now, dt, userRate);
    if (signer.t < signer.end) lags.push(signer.behind(now));
    const hands = ['r', 'l'].map((side) => tl.sample(side, signer.t).W);
    if (hands.some((W) => ![W.x, W.y, W.z].every(Number.isFinite))) throw new Error(`bad pose at ${now}`);
    if (prev) jumps.push(...hands.map((W, k) => W.distanceTo(prev[k]) * 60));
    prev = hands.map((W) => W.clone());
    keyframes = Math.max(keyframes, tl.tracks.r.length);
  }
  if (args.includes('--show')) {                            // (GLOSS) = left out
    for (const u of units) console.log(`${u.t0.toFixed(1).padStart(6)}  ${u.text}\n        ${u.signs.map((x, i) => (played.get(u)?.[i] ? x.gloss : `(${x.gloss})`)).join(' ')}`);
  }
  const s = signer.stats, all = s.signed + s.spelled + s.left;
  const busy = lags.length * dt / 1000;
  console.log(`${path.basename(file)}: ${duration.toFixed(0)} s of ${live ? 'live speech' : 'video'}, ${units.length} clauses, ${all} signs
  signed ${s.signed}, spelled ${s.spelled}, left out ${s.left} (${(100 * s.left / all).toFixed(0)}%)
  speed ${pct(speeds, 0.5).toFixed(2)} median, ${pct(speeds, 0.95).toFixed(2)} at most; ${((s.signed + s.spelled) / busy).toFixed(1)} signs per second
  behind the speaker ${pct(lags, 0.5).toFixed(1)} s median, ${pct(lags, 0.95).toFixed(1)} s for 95% of the time, ${Math.max(...lags).toFixed(1)} s at worst
  hand speed ${pct(jumps, 0.99).toFixed(1)} m/s for 99% of the time, ${Math.max(...jumps).toFixed(1)} m/s at worst; at most ${keyframes} keyframes kept${everyWord ? `\n  playing took ${(wall / 1000 - 8).toFixed(0)} s` : ''}`);
  if (Math.max(...jumps) > 12) failed = true;
}
process.exit(failed ? 1 : 0);
