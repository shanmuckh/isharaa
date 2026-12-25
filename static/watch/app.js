// Watch panel: a video with the signing avatar in the corner.
//
//   sources.js   what is being said: a video file, another tab, the microphone
//   pacing.js    when and how fast to sign it, and what to leave out
//   this file    the player around them: picture, corner avatar, captions,
//                transcript, and the floating window for other tabs and apps
import { createSigner, esc } from '../text2sign/signer.js';
import { LiveSigner } from './pacing.js';
import { FileSource, LiveSource } from './sources.js';

const SIZES = ['22%', '30%', '42%'];     // width of the avatar's window in the picture
const SKIP = 5;                          // s: arrow keys
const IDLE = 2500;                       // ms without a mouse movement before the controls hide
const SILENT = 6;                        // s without any sound before the viewer is told

const ui = {};                           // elements by name; some move to the floating window, where getElementById fails
const state = {
  view: null,                            // the avatar on its canvas
  signer: null,                          // decides what it signs and when
  source: null,                          // what is being said
  said: [],                              // the clauses so far, in order: {unit, row}
  partial: '',                           // live speech that is not a clause yet
  playing: false,                        // what the viewer wants; the video may still have to wait for a moment
  ending: false,                         // the live sound is over, but not everything is signed yet
  floating: null,                        // the window the avatar is in when it is not in the corner
  size: 1, last: 0, loop: 0, checked: 0, shown: {},
};

let initPromise = null;
export function initWatch() {
  initPromise ??= init().catch((e) => { initPromise = null; throw e; });
  return initPromise;
}

async function init() {
  ui.panel = document.getElementById('panel-watch');
  for (const el of ui.panel.querySelectorAll('[id^="watch-"]')) ui[el.id.slice('watch-'.length)] = el;
  try {
    state.view = await createSigner(ui.canvas, 'window', true);
  } catch (e) {
    showError('Could not load the signs. Start the server with “uv run python app.py” and reload.');
    throw e;
  }
  bindControls();
  ui.float.hidden = !('documentPictureInPicture' in window);
  ui.tab.disabled = !navigator.mediaDevices?.getDisplayMedia;
  run(window);
}

// ------------------------------------------------------------ choosing what to watch
async function watch(create) {
  stop();
  forget();
  const on = {
    unit: addClause,
    partial: (text) => { state.partial = text; },
    error: showError,
    ended: () => { state.partial = ''; state.ending = true; },
  };
  const source = state.source = create(on);
  state.signer = new LiveSigner(state.view.timeline, { live: source.live, everyWord: ui.pace.value === 'all' });
  state.signer.onstart = (current) => markSigned(current.unit);
  ui.stage.classList.toggle('live', source.live);
  ui.hint.hidden = true;
  ui.overlay.hidden = false;
  if (!source.live) note('Reading the video…');
  try {
    await source.open();
  } catch (e) {
    if (state.source === source) { stop(); showError(e.message); }
    return;
  }
  if (state.source !== source) return;               // replaced by another one in the meantime
  note('');
  setPlaying(true);
}

const openFile = (file) => file && watch((on) => new FileSource(ui.video, file, on));

async function openTab() {
  hideError();
  LiveSource.prepare();
  let stream;
  try {
    // stay on this page after the choice: the next step is here
    const controller = 'CaptureController' in window ? new CaptureController() : undefined;
    controller?.setFocusBehavior?.('no-focus-change');
    stream = await navigator.mediaDevices.getDisplayMedia({
      controller,
      video: { width: { max: 1920 }, height: { max: 1080 }, frameRate: { max: 30 } },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      selfBrowserSurface: 'exclude', systemAudio: 'include', surfaceSwitching: 'include',
    });
  } catch (e) {
    if (e.name !== 'NotAllowedError') showError(`Could not share that: ${e.message}`);
    return;                                          // NotAllowedError: the viewer closed the dialog
  }
  if (!stream.getAudioTracks().length) {
    stream.getTracks().forEach((t) => t.stop());
    showError('No sound was shared, so there is nothing to sign. Choose a tab and leave “Also share tab audio” on. This works in Chrome and Edge.');
    return;
  }
  watch((on) => new LiveSource(ui.video, stream, on));
}

async function openMicrophone() {
  hideError();
  LiveSource.prepare();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: true, autoGainControl: true },
    });
  } catch (e) {
    showError({
      NotAllowedError: 'Microphone access was blocked. Allow it from the icon in the address bar, then try again.',
      NotFoundError: 'No microphone was found.',
      NotReadableError: 'Another app is using the microphone. Close it and try again.',
    }[e.name] || `Could not start the microphone: ${e.message}`);
    return;
  }
  watch((on) => new LiveSource(ui.video, stream, on));
}

// Back to the start. The transcript stays, to read again what was said.
function stop() {
  state.source?.close();
  state.floating?.close();
  if (document.fullscreenElement) document.exitFullscreen();
  Object.assign(state, { source: null, signer: null, partial: '', ending: false, shown: {} });
  setPlaying(false);
  hideError();
  note('');
  ui.captions.innerHTML = ui.gloss.innerHTML = '';
  ui.time.textContent = '0:00';
  ui.transcript.querySelector('.active')?.classList.remove('active');
  ui.hint.hidden = false;
  ui.overlay.hidden = true;
  ui.stage.classList.remove('live', 'solo');
}

function forget() {
  state.said = [];
  ui.transcript.replaceChildren();
  ui.empty.hidden = false;
  ui.stats.textContent = '';
}

// ------------------------------------------------------------ every frame
// The floating window has its own clock: this tab's stops while another tab is in front.
function run(host) {
  const loop = ++state.loop;
  const step = () => {
    if (loop !== state.loop) return;
    frame();
    host.requestAnimationFrame(step);
  };
  host.requestAnimationFrame(step);
}

function frame() {
  const time = performance.now(), dt = Math.min(time - state.last, 250);
  state.last = time;
  const { source, signer, view } = state;
  if (!source) return;
  if (!state.floating && !ui.panel.classList.contains('active')) {      // the viewer went to another panel
    if (source.live) stop();
    else if (state.playing) { setPlaying(false); ui.video.pause(); }
    return;
  }
  if (state.ending && !signer.busy) {
    stop();
    note('The sound has ended.');
    return;
  }
  const now = source.now;
  if (!source.live) keepTogether(now);
  signer.tick(now, source.live || state.playing ? dt : 0, +ui.speed.value);
  view.draw(signer.t);
  ui.stage.classList.toggle('solo', !source.picture);
  show('gloss', view.caption(signer.t));
  show('captions', ui.cc.checked ? captions(now) : '');
  if (time - state.checked > 250) {
    state.checked = time;
    showProgress(now);
  }
}

// Hold the video while its speech is not understood yet. If every word is to be
// signed, also slow it down or stop it until the hands have caught up.
function keepTogether(now) {
  const { signer, source } = state;
  const starving = source.starving();
  const busy = signer.everyWord && signer.current && signer.t < signer.end;
  const wait = starving || (signer.everyWord && signer.late(now));
  ui.video.playbackRate = +ui.speed.value * (busy ? signer.current.stretch : 1);
  if (ui.video.paused && state.playing && !wait && !ui.video.ended) {
    ui.video.play().catch((e) => { if (e.name === 'NotAllowedError') setPlaying(false); });
  } else if (!ui.video.paused && (wait || !state.playing)) ui.video.pause();
  if (state.playing) note(starving ? 'Understanding the speech…' : '');
}

function show(name, html) {
  if (state.shown[name] === html) return;
  state.shown[name] = html;
  ui[name].innerHTML = html;
}

// Every word that is said, at the moment it is said.
function captions(now) {
  if (state.source.live) {
    const last = state.said.at(-1)?.unit;
    const done = last && now - last.t1 < 6 ? last.text : '';
    return done || state.partial ? `<p>${esc(done)} <i>${esc(state.partial)}</i></p>` : '';
  }
  const { unit } = state.said.findLast((s) => s.unit.t0 <= now + 0.1) || {};
  if (!unit || now > unit.t1 + 1.5) return '';
  const spoken = unit.words.filter((w) => w[1] <= now + 0.05).length;
  const text = (words) => esc(words.map((w) => w[0]).join(' '));
  return `<p>${text(unit.words.slice(0, spoken))} <i>${text(unit.words.slice(spoken))}</i></p>`;
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

function showProgress(now) {
  const { source, signer } = state;
  if (source.live) {
    ui.time.textContent = `Live · ${clock(now)}`;
    if (state.playing) {
      const silent = source.peak < 0.002 && now > SILENT;
      note(silent ? 'No sound is arriving. Is the video playing, and is its sound on?' : state.said.length ? '' : 'Listening…');
    }
  } else {
    const length = ui.video.duration || 0;
    ui.time.textContent = `${clock(now)} / ${clock(length)}`;
    if (!ui.seek.matches(':active')) ui.seek.value = length ? (1000 * now) / length : 0;
    ui.seek.style.setProperty('--at', `${ui.seek.value / 10}%`);
  }
  const { signed, spelled, left } = signer.stats;
  if (!signed && !spelled) return;
  const share = Math.round((100 * (signed + spelled)) / (signed + spelled + left));
  ui.stats.innerHTML = `<b>${share}%</b> signed · <b>${signer.behind(now).toFixed(1)} s</b> behind`;
}

// ------------------------------------------------------------ transcript
function addClause(unit) {
  state.signer.push(unit);
  // after a jump a clause can arrive again, sometimes cut in another place
  state.said = state.said.filter((s) => {
    const again = s.unit.t0 < unit.t1 - 0.1 && s.unit.t1 > unit.t0 + 0.1;
    if (again) s.row.remove();
    return !again;
  });
  const row = document.createElement('button');
  row.className = 'said';
  row.disabled = state.source.live;
  row.innerHTML = `<time>${clock(unit.t0)}</time><span>${esc(unit.text)}</span><span class="said-signs">${
    unit.signs.map((s) => `<i class="${s.kind}">${esc(s.gloss)}</i>`).join('')}</span>`;
  row.addEventListener('click', () => { ui.video.currentTime = unit.t0 + 0.01; setPlaying(true); });
  const k = state.said.findLastIndex((s) => s.unit.t0 <= unit.t0) + 1;
  ui.transcript.insertBefore(row, state.said[k]?.row ?? null);
  state.said.splice(k, 0, { unit, row });
  ui.empty.hidden = true;
}

function markSigned(unit) {
  const row = state.said.find((s) => s.unit === unit)?.row;
  if (!row) return;
  ui.transcript.querySelector('.active')?.classList.remove('active');
  row.classList.add('active');
  row.querySelectorAll('i').forEach((chip, i) => chip.classList.toggle('left-out', !unit.keep[i]));
  if (!ui.transcript.matches(':hover')) {
    ui.transcript.scrollTo({ top: row.offsetTop - (ui.transcript.clientHeight - row.offsetHeight) / 2, behavior: 'smooth' });
  }
}

// ------------------------------------------------------------ the floating window
async function toggleFloating() {
  if (state.floating) { state.floating.close(); return; }
  let floating;
  try {
    floating = await documentPictureInPicture.requestWindow({ width: 340, height: 420 });
  } catch (e) {
    showError(`Could not open the floating window: ${e.message}`);
    return;
  }
  for (const sheet of document.styleSheets) {
    const style = floating.document.createElement('style');
    style.textContent = [...sheet.cssRules].map((r) => r.cssText).join('\n');
    floating.document.head.append(style);
  }
  floating.document.title = 'Ishaara';
  floating.document.body.className = 'floating';
  floating.document.body.append(ui.overlay);
  floating.addEventListener('pagehide', () => {
    state.floating = null;
    ui.stage.insertBefore(ui.overlay, ui.away);
    ui.away.hidden = true;
    ui.float.classList.remove('on');
    run(window);
  });
  state.floating = floating;
  ui.away.hidden = false;
  ui.float.classList.add('on');
  if (document.fullscreenElement) document.exitFullscreen();
  run(floating);
}

// ------------------------------------------------------------ controls
function setPlaying(on) {
  state.playing = on;
  ui.play.classList.toggle('is-playing', on);
  ui.play.setAttribute('aria-label', on ? (state.source?.live ? 'Stop' : 'Pause') : 'Play');
  wake();
}

function togglePlay() {
  const { source } = state;
  if (!source) ui.input.click();
  else if (source.live) stop();
  else if (ui.video.ended) { ui.video.currentTime = 0; setPlaying(true); }
  else setPlaying(!state.playing);
}

function skip(seconds) {
  if (state.source && !state.source.live) {
    ui.video.currentTime = Math.min(Math.max(0, ui.video.currentTime + seconds), ui.video.duration || 0);
  }
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else ui.stage.requestFullscreen();
}

function toggleMute() {
  ui.video.muted = !ui.video.muted;
  ui.mute.classList.toggle('on', ui.video.muted);
  ui.mute.setAttribute('aria-pressed', ui.video.muted);
}

function wake() {
  ui.stage.classList.remove('idle');
  clearTimeout(state.idle);
  state.idle = setTimeout(() => {
    if (state.playing && !ui.stage.querySelector('.player:hover, .player :focus-visible')) ui.stage.classList.add('idle');
  }, IDLE);
}

const KEYS = {
  ' ': togglePlay, k: togglePlay, f: toggleFullscreen, m: toggleMute, c: () => ui.cc.click(),
  ArrowLeft: () => skip(-SKIP), ArrowRight: () => skip(SKIP),
};

function bindControls() {
  ui.input.addEventListener('change', () => { openFile(ui.input.files[0]); ui.input.value = ''; });
  for (const button of [ui.open, ui.file]) button.addEventListener('click', () => ui.input.click());
  ui.tab.addEventListener('click', openTab);
  ui.mic.addEventListener('click', openMicrophone);
  ui.stage.addEventListener('dragover', (e) => e.preventDefault());
  ui.stage.addEventListener('drop', (e) => { e.preventDefault(); openFile(e.dataTransfer.files[0]); });

  ui.play.addEventListener('click', togglePlay);
  ui.video.addEventListener('click', () => state.source && !state.source.live && togglePlay());
  ui.video.addEventListener('ended', () => ui.play.classList.remove('is-playing'));
  ui.video.addEventListener('seeking', () => {
    if (!state.source?.id) return;
    state.signer.clear();
    state.source.jump();
    setPlaying(state.playing);
  });
  ui.seek.addEventListener('input', () => { ui.video.currentTime = (ui.seek.value / 1000) * (ui.video.duration || 0); });
  ui.pace.addEventListener('change', () => { if (state.signer) state.signer.everyWord = ui.pace.value === 'all'; });
  ui.mute.addEventListener('click', toggleMute);
  ui.float.addEventListener('click', toggleFloating);
  ui.back.addEventListener('click', toggleFloating);
  ui.full.addEventListener('click', toggleFullscreen);
  ui.side.addEventListener('click', () => ui.overlay.classList.toggle('left'));
  ui.size.addEventListener('click', () => {
    state.size = (state.size + 1) % SIZES.length;
    ui.stage.style.setProperty('--signer', SIZES[state.size]);
  });
  for (const type of ['pointermove', 'pointerdown', 'focusin']) ui.stage.addEventListener(type, wake);
  document.addEventListener('keydown', (e) => {
    if (!state.source || !ui.panel.classList.contains('active') || e.metaKey || e.ctrlKey || e.altKey) return;
    // a list has its own use for letters, and the space bar presses the button that has the focus
    const at = e.target.closest('select, button, input:not([type=range])');
    if (at?.matches('select') || (at && e.key === ' ')) return;
    const act = KEYS[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (act) { e.preventDefault(); act(); wake(); }
  });
  // play and pause keys on the keyboard and on headphones
  for (const [action, on] of [['play', true], ['pause', false]]) {
    navigator.mediaSession?.setActionHandler(action, () => state.source && !state.source.live && setPlaying(on));
  }
  window.addEventListener('pagehide', () => state.source?.close());
}

function note(text) {
  if (ui.note.textContent !== text) ui.note.textContent = text;
  ui.note.hidden = !text;
}
function showError(message) { ui.error.textContent = message; ui.error.hidden = !message; }
function hideError() { ui.error.hidden = true; }
