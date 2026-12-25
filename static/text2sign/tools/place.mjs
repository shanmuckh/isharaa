// How far in front of the body are the hands of a recorded sign?
//
// The trackers see a flat picture. Where a hand is in it can be trusted, but its
// distance from the body cannot: for signs that touch the face they measure as
// much as for signs held out in front (median 1.32 and 1.19 in their unit). So
// the distance comes from the place: a hand at the head is next to it, any other
// hand is in the signing space, and no hand is inside the body.
//
// A hand closer to the viewer also looks further from the middle of the picture.
// The hands are moved towards the middle by as much, so that from the front they
// cover the same spot as in the recording.
import * as THREE from '../../vendor/three.module.min.js';
import { BODY, Hand } from '../avatar.js';

const SPACE = 0.30;                       // m from the shoulders to a wrist in the signing space ("neutral" in avatar.js)
const BESIDE = 0.08;                      // m, for a hand beside or above the head
const NEAR = 0.10;                        // m from the outline of the head over which one changes into the other
const SKIN = 0.014;                       // m, half a finger
const VIEWER = { y: 1.42, z: 2.4 };       // the camera in front of the avatar
const HEAD = { y: BODY.headCenter[1], rx: 0.92 * BODY.headRadius, ry: 1.12 * BODY.headRadius, rz: BODY.headRadius };
const CHEST = { top: 1.52, rx: 0.177, rz: 0.102 };

const mat = new THREE.MeshBasicMaterial();
const probes = { r: new Hand(1, mat), l: new Hand(-1, mat) };

// Joints, fingertips and palm of the hand in one frame, relative to its wrist.
function points(f, side) {
  const hand = probes[side];
  hand.root.quaternion.set(f[3], f[4], f[5], f[6]);
  hand.setShape({ i: f.slice(7, 11), m: f.slice(11, 15), r: f.slice(15, 19), p: f.slice(19, 23), t: f.slice(23, 28) });
  hand.root.updateMatrixWorld(true);
  return [...Object.values(hand.joints).flat(), ...Object.values(hand.tips), hand.palmPoint, hand.backPoint]
    .map((o) => o.getWorldPosition(new THREE.Vector3()));
}

// -> where the wrist should be, and the closest it may be
function distance(f, pts) {
  let outside = Infinity, least = -Infinity;
  for (const p of pts) {
    const x = f[0] + p.x, y = f[1] + p.y;
    const h = Math.hypot(x / HEAD.rx, (y - HEAD.y) / HEAD.ry);
    outside = Math.min(outside, (h - 1) * HEAD.rz);
    if (h < 1) least = Math.max(least, HEAD.rz * Math.sqrt(1 - h * h) + SKIN - p.z);
    else if (y < CHEST.top && Math.abs(x) < CHEST.rx) least = Math.max(least, CHEST.rz * Math.sqrt(1 - (x / CHEST.rx) ** 2) + SKIN - p.z);
  }
  const u = Math.min(1, Math.max(0, outside / NEAR));
  return { wanted: BESIDE + (SPACE - BESIDE) * u * u * (3 - 2 * u), least };
}

// frames: [Wx,Wy,Wz, Qx,Qy,Qz,Qw, fingers...] or null -> the same with a new wrist position
export function place(frames, side) {
  const hands = frames.map((f) => f && points(f, side));
  const z = frames.map((f, k) => f && distance(f, hands[k]));
  return frames.map((f, k) => {
    if (!f) return null;
    const around = z.slice(Math.max(0, k - 2), k + 3).filter(Boolean);
    const wrist = Math.max(z[k].least, around.reduce((sum, d) => sum + Math.max(d.wanted, d.least), 0) / around.length);
    const scale = (VIEWER.z - wrist) / (VIEWER.z - HEAD.rz);
    const mid = hands[k].reduce((sum, p) => sum.add(p), new THREE.Vector3()).divideScalar(hands[k].length);
    const x = (f[0] + mid.x) * scale - mid.x, y = VIEWER.y + (f[1] + mid.y - VIEWER.y) * scale - mid.y;
    return [x, y, wrist, ...f.slice(3)];
  });
}
