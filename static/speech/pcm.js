// Recorded samples -> 16 kHz, 16-bit mono, which is what the speech recogniser reads.
const TARGET_RATE = 16000;

export function toPcm16(chunks, rate) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const ratio = rate / TARGET_RATE;
  const out = new Int16Array(Math.floor(total / ratio));
  let chunk = 0, pos = 0;
  for (let i = 0; i < out.length; i++) {        // box filter, then decimate
    const n = Math.max(1, Math.floor((i + 1) * ratio) - Math.floor(i * ratio));
    let sum = 0;
    for (let k = 0; k < n; k++) {
      while (chunk < chunks.length && pos >= chunks[chunk].length) { chunk++; pos = 0; }
      if (chunk < chunks.length) sum += chunks[chunk][pos++];
    }
    out[i] = Math.max(-1, Math.min(1, sum / n)) * 32767;
  }
  return out;
}
