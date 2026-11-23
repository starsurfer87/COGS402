/* Pitch-preserving playback: real-time WSOLA (waveform-similarity overlap-add) time-stretch.
   Overlapping Hann-windowed frames are read from the recording at a hop of H*rate samples but written at a
   hop of H, so the audio plays `rate` times as fast without changing pitch. Each frame's start is nudged
   (+/- SEARCH samples) to the spot that best continues the previous frame, which avoids phase cancellation.

   Protocol (main thread -> worklet): {cmd:"load", channels:[Float32Array], } once per recording;
   {cmd:"start", id, from, to, rate} (seconds) to play; {cmd:"stop"}.
   Worklet -> main: {ended:true, id} when a range has played to its end (not after "stop"). */
const N = 1024, H = N / 2;                  // frame / output hop, samples (~21 ms / ~11 ms at 48 kHz)
const SEARCH = 256, STEP = 4, CSTEP = 2;    // search range, candidate step, correlation sample step
const WIN = new Float32Array(N);            // periodic Hann: overlapped at 50% it sums to exactly 1
for (let i = 0; i < N; i++) WIN[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);

class Stretch extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ch = []; this.active = false;
    this.port.onmessage = ({ data: m }) => {
      if (m.cmd === "load") { this.ch = m.channels; this.active = false; }
      else if (m.cmd === "stop") this.active = false;
      else if (m.cmd === "start" && this.ch.length) this.begin(m);
    };
  }
  begin({ id, from, to, rate }) {
    const len = this.ch[0].length;
    this.id = id; this.rate = rate;
    this.end = Math.min(len, Math.round(to * sampleRate));
    this.first = true; this.ideal = Math.round(from * sampleRate); this.prev = this.ideal;
    this.tail = this.ch.map(() => new Float32Array(H));
    this.fifo = this.ch.map(() => new Float32Array(H));
    this.fpos = H;                                   // empty: the first process() call makes a frame
    this.active = true;
  }
  produce() {                                        // writes the next H output samples into this.fifo
    const x0 = this.ch[0], end = this.end, rate = this.rate;
    const at = (a, i) => (i >= 0 && i < end ? a[i] : 0);   // nothing is read from beyond the range
    let p = this.ideal;
    if (!this.first) {
      const nat = this.prev + H, base = Math.round(this.ideal);
      let best = -Infinity;
      for (let d = -SEARCH; d <= SEARCH; d += STEP) {
        const c = base + d;
        if (c < 0) continue;
        let score = 0;
        for (let i = 0; i < H; i += CSTEP) score += at(x0, nat + i) * at(x0, c + i);
        if (score > best) { best = score; p = c; }
      }
      if (best === -Infinity) p = base;
    }
    for (let c = 0; c < this.ch.length; c++) {
      const x = this.ch[c], tail = this.tail[c], out = this.fifo[c];
      for (let i = 0; i < H; i++) {
        out[i] = tail[i] + at(x, p + i) * WIN[i];
        tail[i] = at(x, p + H + i) * WIN[H + i];
      }
    }
    this.prev = p;
    this.ideal += H * rate;
    this.first = false;
  }
  process(_in, outputs) {
    const out = outputs[0];
    if (!this.active || !out.length) return true;
    const n = out[0].length, nch = this.ch.length;
    for (let i = 0; i < n; i++) {
      if (this.fpos >= H) {
        if (!this.first && this.ideal >= this.end) {           // played the whole range
          this.active = false;
          this.port.postMessage({ ended: true, id: this.id });
          break;
        }
        this.produce(); this.fpos = 0;
      }
      for (let c = 0; c < out.length; c++) out[c][i] = this.fifo[Math.min(c, nch - 1)][this.fpos];
      this.fpos++;
    }
    return true;
  }
}
registerProcessor("stretch", Stretch);
