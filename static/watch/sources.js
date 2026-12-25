// Where the speech comes from: a video file, or sound that is happening right
// now (another tab, the microphone). Both deliver units, which are clauses with
// their times and signs (src/interpreter.py), know which moment is playing, and
// put the picture on the page's <video>, if there is one.
import { toPcm16 } from '../speech/pcm.js';

const api = (path) => (window.getApiBase ? window.getApiBase() : '') + path;

async function ask(path, options) {
  try {
    return await fetch(api(path), options);
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new Error('The server is not answering. Is “uv run python app.py” still running?');
  }
}

async function* jsonLines(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (rest + value).split('\n');
    rest = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

async function answer(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok || data.error) throw new Error(data.error || response.statusText);
  return data;
}

// ------------------------------------------------------------ a video file
const READ = 45;        // s of video whose speech is asked for at a time
const AHEAD = 40;       // s: ask for more when less than this is known ahead of the playhead
const SETTLE = 200;     // ms without another jump before the new place is read

export class FileSource {
  live = false;

  // on = {unit(u), error(message)}
  constructor(video, file, on) {
    Object.assign(this, { video, file, on, known: 0, complete: false, hungry: false, id: null });
  }

  async open() {
    this.url = URL.createObjectURL(this.file);
    this.video.src = this.url;
    await new Promise((ok, fail) => {
      this.video.onloadedmetadata = ok;
      this.video.onerror = () => fail(new Error('This browser cannot play this file. MP4 (H.264) and WebM videos work.'));
    });
    const opened = await answer(await ask('/api/watch/open', { method: 'POST', body: this.file }));
    if (this.closed) { this.forget(opened.id); return; }
    this.id = opened.id;
    this.read(this.now);
  }

  get now() { return this.video.currentTime; }
  get picture() { return this.video.videoWidth > 0; }        // a podcast has none

  // Must the video wait, because the speech of the next moment is not understood yet?
  starving() {
    const enough = Math.min(this.now + (this.hungry ? 4 : 0.6), (this.video.duration || Infinity) - 0.2);
    this.hungry = !this.complete && this.known < enough;
    return this.hungry;
  }

  // The viewer jumped to another place.
  jump() {
    this.reader?.abort();
    this.known = this.now;
    this.complete = false;
    clearTimeout(this.settling);
    this.settling = setTimeout(() => this.read(this.now), SETTLE);
  }

  // Get the units from this moment on, and stay AHEAD of the playhead.
  async read(from) {
    this.reader?.abort();
    const { signal } = (this.reader = new AbortController());
    this.known = from;
    this.complete = false;
    try {
      while (!this.complete) {
        const query = `id=${this.id}&from=${this.known}&until=${this.known + READ}`;
        const response = await ask(`/api/watch/units?${query}`, { signal });
        if (!response.ok) await answer(response);
        for await (const row of jsonLines(response.body)) {
          if (signal.aborted) return;
          if (row.error) throw new Error(row.error);
          if (row.end) this.complete = true;
          else if (row.upto !== undefined) this.known = row.upto;
          else this.on.unit(row);
        }
        if (!this.complete) await this.untilNear(signal);
      }
    } catch (e) {
      if (signal.aborted) return;
      this.complete = true;                                  // play on without signs
      this.on.error(e.message);
    }
  }

  untilNear(signal) {
    return new Promise((ok) => {
      const check = () => {
        if (!signal.aborted && this.now < this.known - AHEAD) return;
        this.video.removeEventListener('timeupdate', check);
        ok();
      };
      this.video.addEventListener('timeupdate', check);
      signal.addEventListener('abort', check);
      check();
    });
  }

  forget(id) { navigator.sendBeacon(api(`/api/watch/close?id=${id}`)); }

  close() {
    this.closed = true;
    clearTimeout(this.settling);
    this.reader?.abort();
    this.video.onerror = this.video.onloadedmetadata = null;
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.load();
    URL.revokeObjectURL(this.url);
    if (this.id) this.forget(this.id);
  }
}

// ------------------------------------------------------------ live sound
const RATE = 16000;     // what the speech recogniser works with
const STEP = 0.5;       // s of new sound that are worth asking about
const LIMIT = 30;       // s of unsent sound to keep if the server does not answer

export class LiveSource {
  live = true;

  // on = {unit(u), partial(text), error(message or '' if it is over), ended()}
  constructor(video, stream, on) {
    Object.assign(this, { video, stream, on, chunks: [], waiting: 0, heard: 0, clock: 0, peak: 0, busy: false });
    this.begin();
    const [picture] = stream.getVideoTracks();
    // a picture of the whole screen would show this page inside itself
    this.picture = !!picture && picture.getSettings().displaySurface !== 'monitor';
    if (this.picture) {
      video.srcObject = new MediaStream([picture]);
      video.play().catch(() => {});
    }
  }

  async open() {
    const sound = new MediaStream(this.stream.getAudioTracks());
    try {
      this.ctx = new AudioContext({ sampleRate: RATE });       // the browser converts the sound
      this.input = this.ctx.createMediaStreamSource(sound);
    } catch (e) {                                              // Firefox does not mix sample rates
      this.ctx?.close();
      this.ctx = new AudioContext();
      this.input = this.ctx.createMediaStreamSource(sound);
    }
    await this.ctx.resume();
    await this.ctx.audioWorklet.addModule(new URL('../speech/capture-worklet.js', import.meta.url));
    // one channel: a voice may be on the right side only
    this.node = new AudioWorkletNode(this.ctx, 'capture-processor', { channelCount: 1, channelCountMode: 'explicit' });
    this.node.port.onmessage = (e) => this.hear(e.data);
    const mute = this.ctx.createGain();                        // a silent way out keeps the node running
    mute.gain.value = 0;
    this.input.connect(this.node).connect(mute).connect(this.ctx.destination);
    for (const track of this.stream.getTracks()) track.addEventListener('ended', () => this.finish());
  }

  // Have the speech model ready by the time the viewer has chosen a tab.
  static prepare() { ask('/api/watch/wake', { method: 'POST' }).catch(() => {}); }

  // The server counts the seconds of a session from its first sound.
  begin() {
    this.session = crypto.randomUUID();
    this.began = this.heard - this.waiting;
  }

  // Seconds of sound so far; the clock runs on between two pieces.
  get now() {
    if (!this.heard) return 0;
    return this.heard / this.ctx.sampleRate + Math.min(0.3, (performance.now() - this.clock) / 1000);
  }

  // Runs for every piece of sound, also while this page is in the background.
  hear(chunk) {
    this.chunks.push(chunk);
    this.waiting += chunk.length;
    this.heard += chunk.length;
    this.clock = performance.now();
    this.peak = chunk.reduce((a, v) => Math.max(a, Math.abs(v)), this.peak * 0.998);
    if (!this.busy && this.waiting >= STEP * this.ctx.sampleRate) this.send();
    while (this.waiting > LIMIT * this.ctx.sampleRate) {       // the server never counts these
      const lost = this.chunks.shift().length;
      this.waiting -= lost;
      this.heard -= lost;
    }
  }

  async send(final = false) {
    this.busy = true;
    const pcm = toPcm16(this.chunks, this.ctx.sampleRate);
    this.chunks = [];
    this.waiting = 0;
    try {
      const url = `/api/watch/live?session=${this.session}${final ? '&final=1' : ''}`;
      const { units, partial } = await answer(await ask(url, { method: 'POST', body: pcm.buffer }));
      if (this.closed) return;
      const s = this.began / this.ctx.sampleRate;
      for (const u of units) {
        this.on.unit({ ...u, t0: u.t0 + s, t1: u.t1 + s, words: u.words.map(([w, a, b]) => [w, a + s, b + s]) });
      }
      this.on.partial(partial);
      if (this.failed) this.on.error('');
      this.failed = false;
    } catch (e) {
      if (this.closed) return;
      this.failed = true;
      this.begin();                                            // the server may have lost the old session
      this.on.error(e.message);
    } finally {
      this.busy = false;
    }
  }

  // The sound is over (the tab was closed, or the viewer stopped sharing it).
  async finish() {
    if (this.finished) return;
    this.finished = true;
    if (this.node) this.node.port.onmessage = null;
    while (this.busy) await new Promise((ok) => setTimeout(ok, 50));
    if (this.node) await this.send(true);
    this.stream.getTracks().forEach((t) => t.stop());
    this.ctx?.close();
    if (!this.closed) this.on.ended();
  }

  close() {
    this.closed = true;
    this.video.srcObject = null;
    this.stream.getTracks().forEach((t) => t.stop());
    this.finish();
  }
}
