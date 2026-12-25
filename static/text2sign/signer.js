// The avatar on a canvas, performing a timeline. Text to Sign and Watch both use it.
import * as THREE from '../vendor/three.module.min.js';
import { Avatar, Hand, HandshapeLibrary, createStage } from './avatar.js';
import { Timeline } from './timeline.js';

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// The vocabulary, loaded once: hand-authored signs, signs captured from real
// signers, and the handshapes they are made of.
let loading = null;
function loadSigns() {
  loading ??= (async () => {
    const response = await fetch((window.getApiBase ? window.getApiBase() : '') + '/api/sign-data');
    const data = await response.json();
    return {
      lex: { ...data.lexicon, signs: { ...data.lexicon.signs, ...(data.captured || {}) } },
      lib: new HandshapeLibrary(data.handshapes),
    };
  })().catch((e) => { loading = null; throw e; });
  return loading;
}

// running: signs follow each other as in conversation (see timeline.js)
export async function createSigner(canvas, view = 'front', running = false) {
  const { lex, lib } = await loadSigns();
  const stage = createStage(canvas);
  stage.setView(view);
  const avatar = new Avatar(lib);
  stage.scene.add(avatar.group);
  const probeMat = new THREE.MeshBasicMaterial();
  const timeline = new Timeline(lib, lex, { r: new Hand(1, probeMat), l: new Hand(-1, probeMat) }, running);
  let width = 0, height = 0;
  return {
    lex, stage, timeline,

    draw(t) {
      if (canvas.clientWidth !== width || canvas.clientHeight !== height) {
        width = canvas.clientWidth;
        height = canvas.clientHeight;
        stage.resize();
      }
      avatar.setArm('r', timeline.sample('r', t));
      avatar.setArm('l', timeline.sample('l', t));
      const face = timeline.face(t);
      face.tilt = Math.sin(performance.now() * 0.0011) * 0.012;      // idle life
      avatar.setFace(face);
      stage.render();
    },

    // The gloss being signed at time t as HTML; in a fingerspelled word the current letter is marked.
    caption(t) {
      const seg = timeline.activeSegment(t);
      if (!seg?.letters) return seg ? esc(seg.gloss) : '';
      const cur = seg.letters.reduce((k, l, i) => (t >= l.t ? i : k), 0);
      return seg.letters.map((l, i) => (i === cur ? `<u>${esc(l.ch)}</u>` : esc(l.ch))).join('');
    },
  };
}
