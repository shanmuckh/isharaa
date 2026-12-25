// Kinematic validation of the sign lexicon (runs the real renderer code in
// node, no browser needed):   node static/text2sign/tools/validate.mjs
//
// For every sign: resolves all keyframes (handshape, location, orientation,
// contact point), compiles it into a timeline and checks that
//   - palm and finger directions are not (anti)parallel (degenerate rotation)
//   - every wrist target is within arm reach of its shoulder
//   - sampled motion has no NaNs and wrist speed stays below a sane limit
// For every sign captured from a real signer: complete, finite frames, a hand
// that is seen most of the time, within reach, and no jumps.
import { fileURLToPath } from 'url';
import fs from 'fs';
import path from 'path';
import * as THREE from '../../vendor/three.module.min.js';
import { Hand, HandshapeLibrary, BODY, S, parseDir } from '../avatar.js';
import { Timeline } from '../timeline.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const dataDir = path.join(here, '..', '..', '..', 'src', 'text2sign', 'data');
const read = (f) => JSON.parse(fs.readFileSync(path.join(dataDir, f), 'utf8'));
const lex = read('lexicon.json');
const lib = new HandshapeLibrary(read('handshapes.json'));
const mat = new THREE.MeshBasicMaterial();
const tl = new Timeline(lib, lex, { r: new Hand(1, mat), l: new Hand(-1, mat) });
const reach = BODY.upperArm + BODY.foreArm;
const shoulder = { r: S(BODY.shoulderR), l: S(BODY.shoulderL) };
const MAX_SPEED = 2.6; // m/s

const problems = [];
for (const [id, sign] of Object.entries(lex.signs)) {
  try {
    for (const side of ['r', 'l']) {
      const frames = sign[side];
      if (!Array.isArray(frames)) continue;
      let palm, fing;
      for (const f of frames) {
        palm = f.palm ?? palm; fing = f.fing ?? fing;
        if (Math.abs(parseDir(palm).dot(parseDir(fing))) > 0.95) problems.push(`${id}/${side}: palm "${palm}" ~ parallel to fingers "${fing}"`);
      }
    }
    tl.compile({ items: [{ kind: 'sign', id, gloss: id }], nmm: [] });
    for (const side of ['r', 'l']) {
      for (const k of tl.tracks[side]) {
        const d = k.W.distanceTo(shoulder[side]);
        if (d > reach - 0.005) { problems.push(`${id}/${side}: target ${d.toFixed(3)} m from shoulder (reach ${reach.toFixed(2)})`); break; }
      }
      let prev = null;
      for (let t = 0; t <= tl.duration; t += 1000 / 60) {
        const W = tl.sample(side, t).W;
        if (![W.x, W.y, W.z].every(Number.isFinite)) { problems.push(`${id}/${side}: NaN at ${t | 0} ms`); break; }
        if (prev && W.distanceTo(prev) * 60 > MAX_SPEED) { problems.push(`${id}/${side}: wrist speed ${(W.distanceTo(prev) * 60).toFixed(2)} m/s at ${t | 0} ms`); break; }
        prev = W;
      }
    }
  } catch (e) {
    problems.push(`${id}: ${e.message}`);
  }
}
tl.compile({ items: [{ kind: 'fs', word: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', gloss: 'fs' }], nmm: [] });

const FRAME = 28;                                          // numbers per frame
const STRETCH = 0.10;                                      // m past the avatar's reach: its hand stops that much short
const JUMP = 5.5;                                          // m/s
const wrist = (f) => new THREE.Vector3(f[0], f[1], f[2]);
let captured = 0;
for (const file of ['clips.json', 'clips_wlasl.json']) {
  for (const [id, clip] of Object.entries(read(file).clips)) {
    captured++;
    const seconds = (clip.r?.length - 1) / clip.fps;
    if (!(seconds > 0.2 && seconds < 5)) problems.push(`${id}: lasts ${seconds} s`);
    for (const side of ['r', 'l']) {
      const frames = clip[side];
      if (!frames) continue;
      if (frames.length !== clip.r.length) problems.push(`${id}/${side}: ${frames.length} frames, the other hand has ${clip.r.length}`);
      if (side === 'r' && frames.filter(Boolean).length < frames.length / 2) problems.push(`${id}: hand seen in less than half of the frames`);
      const seen = frames.filter(Boolean);
      if (!seen.every((f) => f.length === FRAME && f.every(Number.isFinite) && Math.abs(Math.hypot(...f.slice(3, 7)) - 1) < 0.02)) {
        problems.push(`${id}/${side}: broken frame`);
        continue;
      }
      const far = Math.max(...seen.map((f) => wrist(f).distanceTo(shoulder[side]))) - reach;
      if (far > STRETCH) problems.push(`${id}/${side}: ${far.toFixed(2)} m out of reach`);
      const speed = Math.max(0, ...frames.slice(1).map((f, k) => (f && frames[k] ? wrist(f).distanceTo(wrist(frames[k])) * clip.fps : 0)));
      if (speed > JUMP) problems.push(`${id}/${side}: wrist jumps at ${speed.toFixed(1)} m/s`);
    }
  }
}

const n = Object.keys(lex.signs).length;
if (problems.length) {
  console.log(problems.join('\n'));
  console.log(`\n${problems.length} problem(s) in ${n} + ${captured} signs`);
  process.exit(1);
}
console.log(`OK: ${n} signs, ${lib.names().length} handshapes and the fingerspelling alphabet compile cleanly; ${captured} captured signs are sound`);
