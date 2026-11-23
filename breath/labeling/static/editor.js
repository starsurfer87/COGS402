"use strict";
/* Breath labeler front end (labeling/DESIGN.md). Rendering and interaction
   only: parsing, validation, key-event conversion and saving are in Python. */

const LABELS = ["inhale", "exhale", "ignore"];          // what can be placed by hand
const KEYS = { inhale: "I", exhale: "E", ignore: "X" };
const NAMES = { inhale: "Inhale", exhale: "Exhale", hold_in: "Hold in", hold_out: "Hold out", ignore: "Ignore" };
const MIN_LEN = 0.05;                       // shortest segment, seconds
const EDGE_PX = 6, SNAP_PX = 8, DRAG_PX = 3;
const RULER = 24, LANE_IGN = 22, LANE_MAIN = 52;
const WHEEL_ZOOM = 0.002;                   // zoom per wheel pixel: a 100px notch changes the view by ~10%
const LIVE_WINDOW = 12;                    // seconds of waveform shown while recording
const MIN_PEAK = 0.01;                      // never amplify silence more than 100x
const HEADROOM = 0.8;                       // editor: the loud peak reaches 80% of the height, so louder bits don't clip
const DEFAULT_LIVE_GAIN = 8;                // live view: fixed gain (full height at 1/8 of full scale)

const $ = id => document.getElementById(id);
const cv = $("canvas"), g = cv.getContext("2d");

const S = {
  info: null, segs: [], holds: [], outer: [], notice: "", nextId: 1, sel: null, drawLabel: "inhale",
  view: { t0: 0, t1: 10 }, playhead: 0, peaks: null,
  undo: [], redo: [], dirty: false,
  audioCtx: null, buffer: null, src: null, playing: false, range: null, ctxStart: 0,
  recording: false, recTimer: null, held: new Set(),
  live: null, liveBusy: false,                        // live recording view
  gain: 1,                                            // editor waveform scale: HEADROOM / loud peak
  drag: null, hoverT: null, msg: "", msgUntil: 0,
};
let W = 0, H = 0;

/* ---------- helpers ---------- */
const dur = () => (S.info ? S.info.duration : 0);
const span = () => S.view.t1 - S.view.t0;
const tx = t => (t - S.view.t0) / span() * W;
const xt = x => S.view.t0 + x / W * span();
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const round3 = v => Math.round(v * 1000) / 1000;
const waveBottom = () => H - LANE_MAIN - LANE_IGN;
const selSeg = () => S.segs.find(s => s.id === S.sel) || null;
const isIgnore = s => s.label === "ignore";

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

async function api(path, method = "GET", body) {
  const r = await fetch(path, {
    method, headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = null;
  if ((r.headers.get("Content-Type") || "").includes("json")) data = await r.json();
  if (!r.ok) {
    const e = new Error((data && data.error) || r.statusText);
    e.problems = (data && data.problems) || [];
    throw e;
  }
  return data;
}

function setStatus(msg, ms = 5000) { S.msg = msg; S.msgUntil = Date.now() + ms; renderStatus(); }

function renderStatus() {
  let text;
  if (S.msg && Date.now() < S.msgUntil) text = S.msg;
  else {
    const parts = [];
    if (S.recording) parts.push("● Recording – hold I (inhale) or E (exhale)  [" + (S.held.size ? [...S.held].map(l => NAMES[l]).join(" + ") : "no key held") + "]");
    if (S.hoverT !== null) parts.push(S.hoverT.toFixed(3) + " s");
    if (dur()) parts.push("playhead " + S.playhead.toFixed(3) + " s");
    const s = selSeg();
    if (s) parts.push(`selected: ${NAMES[s.label]} ${s.start.toFixed(3)}–${s.end.toFixed(3)} s (${(s.end - s.start).toFixed(3)} s)`);
    parts.push(S.segs.length + " segments, " + S.holds.length + " holds" + (S.dirty ? " – unsaved changes" : ""));
    text = parts.join("   |   ");
  }
  $("status").textContent = text;
}

/* problems = things wrong with the file; notice = an informational message */
function showProblems(list, notice = "") {
  const b = $("banner"), lines = [];
  if (list.length) lines.push("Problems with the labels:", ...list);
  if (notice) lines.push(notice);
  b.hidden = !lines.length;
  b.textContent = lines.join("\n");
}

/* ---------- inferred holds (computed by the server, never edited) ---------- */
const holdMin = () => parseFloat($("holdMin").value) || 0;
const plainSegs = () => S.segs.map(s => ({ start: round3(s.start), end: round3(s.end), label: s.label }));
let holdToken = 0;
async function refreshHolds() {
  if (!dur()) return;
  const token = ++holdToken;
  try {
    const r = await api("/api/holds", "POST", { segments: plainSegs(), hold_min: holdMin() });
    if (token === holdToken) { S.holds = r.holds; S.outer = r.outer; draw(); renderStatus(); }
  } catch (e) { setStatus("Could not infer holds: " + e.message); }
}

/* ---------- history ---------- */
const snapshot = () => JSON.stringify(S.segs.map(({ id, start, end, label }) => ({ id, start, end, label })));
function restore(str) {
  S.segs = JSON.parse(str);
  if (!selSeg()) S.sel = null;
}
function commit(before) {
  if (snapshot() !== before) { S.undo.push(before); S.redo = []; S.dirty = true; refreshHolds(); }
  updateButtons(); draw();
}
function undo() { if (!S.undo.length) return; S.redo.push(snapshot()); restore(S.undo.pop()); S.dirty = true; refreshHolds(); updateButtons(); draw(); }
function redo() { if (!S.redo.length) return; S.undo.push(snapshot()); restore(S.redo.pop()); S.dirty = true; refreshHolds(); updateButtons(); draw(); }

/* ---------- segment geometry ---------- */
/* Free interval a segment may occupy: scored segments cannot overlap each
   other (ignore may overlap anything). */
function limits(seg) {
  if (isIgnore(seg)) return { lo: 0, hi: dur() };
  let lo = 0, hi = dur();
  for (const o of S.segs) {
    if (o === seg || isIgnore(o)) continue;
    if (o.end <= seg.start + 1e-9) lo = Math.max(lo, o.end);
    if (o.start >= seg.end - 1e-9) hi = Math.min(hi, o.start);
  }
  return { lo, hi };
}
function freeAround(t, label) {              // interval around time t for a new segment
  if (label === "ignore") return { lo: 0, hi: dur() };
  let lo = 0, hi = dur();
  for (const o of S.segs) {
    if (isIgnore(o)) continue;
    if (o.end <= t) lo = Math.max(lo, o.end);
    if (o.start >= t) hi = Math.min(hi, o.start);
  }
  return { lo, hi };
}
function overlapsScored(seg) {
  return S.segs.some(o => o !== seg && !isIgnore(o) && o.start < seg.end - 1e-9 && o.end > seg.start + 1e-9);
}

/* ---------- editing operations ---------- */
function select(id) { S.sel = id; refreshPalette(); updateButtons(); draw(); }

function deleteSel() {
  const s = selSeg(); if (!s) return;
  const before = snapshot();
  S.segs = S.segs.filter(o => o !== s); S.sel = null;
  commit(before); refreshPalette();
}
function relabelSel(label) {
  const s = selSeg(); if (!s || s.label === label) return;
  const before = snapshot(), old = s.label;
  s.label = label;
  if (!isIgnore(s) && overlapsScored(s)) { s.label = old; setStatus("Can't relabel: it would overlap another scored segment."); return; }
  commit(before); refreshPalette();
}
function splitAtPlayhead() {
  const s = selSeg(); if (!s) return;
  const t = S.playhead;
  if (t <= s.start + MIN_LEN || t >= s.end - MIN_LEN) { setStatus("Move the playhead inside the selected segment (click the waveform), then split."); return; }
  const before = snapshot();
  S.segs.push({ id: S.nextId++, start: t, end: s.end, label: s.label });
  s.end = t;
  commit(before);
}
function mergeNext() {
  const s = selSeg(); if (!s) return;
  const next = S.segs.filter(o => o !== s && isIgnore(o) === isIgnore(s) && o.start >= s.end - 1e-9)
                     .sort((a, b) => a.start - b.start)[0];
  if (!next) { setStatus("There is no later segment to merge with."); return; }
  if (next.label !== s.label) { setStatus("Merge needs the next segment to have the same label (relabel it first)."); return; }
  const before = snapshot();
  s.end = next.end; S.segs = S.segs.filter(o => o !== next);
  commit(before);
}
async function save() {
  if (!dur()) return;
  try {
    const r = await api("/api/labels", "POST", { segments: plainSegs(), hold_min: holdMin() });
    S.holds = r.holds; S.outer = r.outer; S.dirty = false; showProblems([]);
    setStatus(`Saved ${S.info.labels_file} (${S.segs.length} segments + ${S.holds.length} inferred holds` +
              ` + ${S.outer.length} ignored head/tail)`);
    updateButtons(); draw();
    const b = $("saveBtn");                              // brief confirmation on the button itself
    b.textContent = "Saved ✓"; b.classList.add("saved"); b.blur();
    clearTimeout(saveFlash);
    saveFlash = setTimeout(() => { b.textContent = "Save"; b.classList.remove("saved"); }, 1500);
  } catch (e) { showProblems([e.message, ...e.problems]); }
}
let saveFlash = null;

/* ---------- view ---------- */
function setView(t0, t1) {
  const d = dur(), sp = clamp(t1 - t0, Math.min(0.2, d), d);
  t0 = clamp(t0, 0, Math.max(0, d - sp));
  S.view = { t0, t1: t0 + sp };
  requestPeaks(); draw();
}
function zoomBy(factor, anchor) {
  const sp = span(), n = clamp(sp * factor, Math.min(0.2, dur()), dur());
  const f = (anchor - S.view.t0) / sp;
  setView(anchor - f * n, anchor - f * n + n);
}
function panBy(frac) { setView(S.view.t0 + frac * span(), S.view.t1 + frac * span()); }

let peakTimer = null, peakToken = 0;
function requestPeaks() {
  if (!dur() || !W) return;
  clearTimeout(peakTimer);
  peakTimer = setTimeout(async () => {
    const t0 = Math.max(0, S.view.t0), t1 = Math.min(dur(), S.view.t1), token = ++peakToken;
    try {
      const p = await api(`/api/peaks?start=${t0}&end=${t1}&bins=${Math.max(1, Math.round(W))}`);
      if (token === peakToken) { S.peaks = { t0, t1, min: p.min, max: p.max }; draw(); }
    } catch (e) { /* keep the old peaks */ }
  }, 40);
}

/* ---------- drawing ---------- */
function resize() {
  const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
  g.setTransform(d, 0, 0, d, 0, 0);
  W = r.width; H = r.height;
  requestPeaks(); draw();
}

function fmtTime(t, step) {
  const m = Math.floor(t / 60), s = t - m * 60;
  const dec = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  const ss = s.toFixed(dec).padStart(dec ? dec + 3 : 2, "0");
  return m ? `${m}:${ss}` : s.toFixed(dec) + "s";
}

function draw() {
  if (!W) return;
  const C = {
    bg: css("--wavebg"), wave: css("--wave"), ink: css("--ink"), muted: css("--muted"), line: css("--line"),
    play: css("--playhead"), panel: css("--panel"),
    inhale: css("--inhale"), exhale: css("--exhale"), hold_in: css("--hold_in"), hold_out: css("--hold_out"), ignore: css("--ignore"),
  };
  g.clearRect(0, 0, W, H);
  g.fillStyle = C.bg; g.fillRect(0, 0, W, H);
  g.font = "12px system-ui, sans-serif"; g.textBaseline = "middle";

  if (S.recording) { drawLive(C); return; }
  if (!dur()) {
    g.fillStyle = C.muted; g.textAlign = "center";
    g.fillText("Press Record, then hold I while inhaling and E while exhaling", W / 2, H / 2);
    return;
  }

  const wb = waveBottom(), ignTop = H - LANE_IGN;
  // label bands behind the waveform
  for (const s of [...S.segs, ...S.holds, ...S.outer]) {
    const x0 = tx(s.start), x1 = tx(s.end);
    if (x1 < 0 || x0 > W) continue;
    g.globalAlpha = 0.13; g.fillStyle = C[s.label];
    g.fillRect(x0, RULER, Math.max(1, x1 - x0), wb - RULER);
  }
  g.globalAlpha = 1;

  // waveform
  const cy = (RULER + wb) / 2, half = (wb - RULER) / 2 - 2, p = S.peaks;
  g.strokeStyle = C.line; g.beginPath(); g.moveTo(0, cy + .5); g.lineTo(W, cy + .5); g.stroke();
  if (p && p.min.length) drawWave(C, cy, half, S.gain, p.min, p.max, p.t0, p.t1);

  // lanes
  g.fillStyle = C.panel; g.fillRect(0, wb, W, H - wb);
  g.strokeStyle = C.line; g.beginPath(); g.moveTo(0, wb + .5); g.lineTo(W, wb + .5); g.moveTo(0, ignTop + .5); g.lineTo(W, ignTop + .5); g.stroke();
  for (const s of [...S.holds, ...S.outer]) drawInferred(s, C, wb);
  for (const s of S.segs) drawSeg(s, C, wb, ignTop);

  drawRuler(C);

  // playhead
  const px = tx(S.playhead);
  if (px >= 0 && px <= W) {
    g.strokeStyle = C.play; g.lineWidth = 1.5; g.beginPath(); g.moveTo(px, RULER - 6); g.lineTo(px, H); g.stroke(); g.lineWidth = 1;
    g.fillStyle = C.play; g.beginPath(); g.moveTo(px - 5, RULER - 8); g.lineTo(px + 5, RULER - 8); g.lineTo(px, RULER - 1); g.fill();
  }
}

function drawSeg(s, C, wb, ignTop) {
  const x0 = tx(s.start), x1 = tx(s.end);
  if (x1 < 0 || x0 > W) return;
  const ign = isIgnore(s), top = (ign ? ignTop : wb) + 3, h = (ign ? LANE_IGN : LANE_MAIN) - 6;
  const w = Math.max(2, x1 - x0);
  g.globalAlpha = ign ? 0.65 : 0.85; g.fillStyle = C[s.label]; g.fillRect(x0, top, w, h); g.globalAlpha = 1;
  if (s.id === S.sel) {
    g.strokeStyle = C.ink; g.lineWidth = 2; g.strokeRect(x0 + 1, top + 1, w - 2, h - 2); g.lineWidth = 1;
    g.fillStyle = C.ink; g.fillRect(x0, top, 3, h); g.fillRect(x0 + w - 3, top, 3, h);
  }
  if (w > 44) {
    g.fillStyle = "#fff"; g.textAlign = "left";
    const text = w > 120 ? `${NAMES[s.label]}  ${(s.end - s.start).toFixed(2)}s` : NAMES[s.label];
    g.save(); g.beginPath(); g.rect(x0, top, w, h); g.clip(); g.fillText(text, Math.max(x0, 0) + 6, top + h / 2); g.restore();
  }
}

/* Min/max peaks covering [t0, t1], scaled by `gain` so the loud peak reaches the
   top and bottom of the waveform area. */
function drawWave(C, cy, half, gain, mins, maxs, t0, t1) {
  const n = mins.length;
  g.strokeStyle = C.wave; g.beginPath();
  for (let x = 0; x < W; x++) {
    const t = xt(x);
    if (t < t0 || t >= t1) continue;
    const k = Math.min(n - 1, Math.floor((t - t0) / (t1 - t0) * n));
    const y1 = cy - clamp(maxs[k] * gain, -1, 1) * half;
    const y2 = Math.max(cy - clamp(mins[k] * gain, -1, 1) * half, y1 + 1);
    g.moveTo(x + .5, y1); g.lineTo(x + .5, y2);
  }
  g.stroke();
}

/* While recording: the last LIVE_WINDOW seconds scroll past, with the keys you
   are holding shown on the waveform and a large clock. */
function drawLive(C) {
  const L = S.live, wb = waveBottom(), cy = (RULER + wb) / 2, half = (wb - RULER) / 2 - 2;
  g.strokeStyle = C.line; g.beginPath(); g.moveTo(0, cy + .5); g.lineTo(W, cy + .5); g.stroke();
  g.fillStyle = C.panel; g.fillRect(0, wb, W, H - wb);
  g.strokeStyle = C.line; g.beginPath(); g.moveTo(0, wb + .5); g.lineTo(W, wb + .5); g.stroke();
  if (L) {
    const top = wb + 3, h = H - wb - 6;
    for (const m of L.marks) {                          // keys held, with no lag applied
      const x0 = tx(m.start), x1 = tx(m.end), w = Math.max(2, x1 - x0);
      if (x1 < 0 || x0 > W) continue;
      g.globalAlpha = 0.13; g.fillStyle = C[m.label]; g.fillRect(x0, RULER, w, wb - RULER);
      g.globalAlpha = 0.85; g.fillRect(x0, top, w, h); g.globalAlpha = 1;
      if (w > 44) { g.fillStyle = "#fff"; g.textAlign = "left"; g.fillText(NAMES[m.label], Math.max(x0, 0) + 6, top + h / 2); }
    }
    // Fixed gain (set in the toolbar), so the picture doesn't rescale as you breathe.
    if (L.min.length) drawWave(C, cy, half, parseFloat($("liveGain").value) || DEFAULT_LIVE_GAIN, L.min, L.max, L.start, L.end);
  }
  drawRuler(C);

  // running clock, bottom middle of the waveform
  const t = L ? L.t : 0, m = Math.floor(t / 60), s = t - m * 60;
  const clock = `${m}:${s.toFixed(1).padStart(4, "0")}`;
  const size = Math.max(30, Math.min(60, (wb - RULER) * 0.18));
  g.font = `600 ${size}px system-ui, sans-serif`; g.textAlign = "left"; g.textBaseline = "alphabetic";
  const tw = g.measureText(clock).width, dot = size * 0.34, pad = 12, hint = 18;
  const pw = tw + dot + size * 0.3 + pad * 2, ph = size * 1.1 + hint + pad;
  const bx = (W - pw) / 2, by = wb - ph - 8;
  g.globalAlpha = 0.88; g.fillStyle = C.panel; g.fillRect(bx, by, pw, ph);
  g.globalAlpha = 1;
  g.fillStyle = C.play; g.beginPath(); g.arc(bx + pad + dot / 2, by + pad / 2 + size * 0.62, dot / 2, 0, 2 * Math.PI); g.fill();
  g.fillStyle = C.ink; g.fillText(clock, bx + pad + dot + size * 0.3, by + pad / 2 + size * 0.9);
  g.font = "12px system-ui, sans-serif"; g.textBaseline = "middle"; g.textAlign = "center";
  g.fillStyle = C.muted;
  g.fillText("hold I = inhale, E = exhale, then press Stop", W / 2, by + ph - hint / 2 - 2);
}

/* An inferred segment, striped so it reads as "derived" and not selectable: a
   hold (in the main lane) or the ignored stretch before the first / after the
   last inhale or exhale (in the ignore lane). */
function drawInferred(s, C, wb) {
  const x0 = tx(s.start), x1 = tx(s.end);
  if (x1 < 0 || x0 > W) return;
  const ign = isIgnore(s), top = (ign ? H - LANE_IGN : wb) + 3, h = (ign ? LANE_IGN : LANE_MAIN) - 6;
  const w = Math.max(2, x1 - x0);
  g.save();
  g.beginPath(); g.rect(x0, top, w, h); g.clip();
  g.globalAlpha = 0.28; g.fillStyle = C[s.label]; g.fillRect(x0, top, w, h);
  g.globalAlpha = 0.7; g.strokeStyle = C[s.label]; g.lineWidth = 2;
  g.beginPath();
  for (let x = Math.floor(x0) - h; x < x0 + w; x += 9) { g.moveTo(x, top + h); g.lineTo(x + h, top); }
  g.stroke();
  g.globalAlpha = 1; g.lineWidth = 1;
  if (w > 60) {
    g.fillStyle = C.ink; g.textAlign = "left";
    g.fillText(`${NAMES[s.label]}  ${(s.end - s.start).toFixed(2)}s`, Math.max(x0, 0) + 6, top + h / 2);
  }
  g.restore();
}

function drawRuler(C) {
  g.fillStyle = C.panel; g.fillRect(0, 0, W, RULER);
  g.strokeStyle = C.line; g.beginPath(); g.moveTo(0, RULER + .5); g.lineTo(W, RULER + .5); g.stroke();
  const steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  const step = steps.find(s => s / span() * W >= 90) || 600;
  g.fillStyle = C.muted; g.textAlign = "left";
  for (let i = Math.ceil(S.view.t0 / step); i * step <= S.view.t1; i++) {
    const t = i * step, x = Math.round(tx(t)) + .5;
    if (t < 0) continue;
    g.strokeStyle = C.line; g.beginPath(); g.moveTo(x, RULER - 8); g.lineTo(x, RULER); g.stroke();
    g.fillText(fmtTime(t, step), x + 3, RULER / 2 - 2);
  }
}

/* ---------- hit testing and mouse ---------- */
function pos(e) { const r = cv.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }

function hitTest(x, y) {
  if (y < RULER) return null;
  const t = xt(x), tol = EDGE_PX / W * span(), inIgn = y >= H - LANE_IGN;
  const cands = S.segs.filter(s => isIgnore(s) === inIgn);
  let best = null;
  for (const s of cands) for (const part of ["start", "end"]) {
    const d = Math.abs(t - s[part]);
    if (d <= tol && (!best || d < best.d)) best = { seg: s, part, d };
  }
  if (best) return best;
  const body = cands.find(s => t >= s.start && t <= s.end);
  return body ? { seg: body, part: "body" } : null;
}

/* The playhead (red line) can be grabbed within PLAYHEAD_PX of it. Segment
   edges win over it, so a playhead sitting on an edge doesn't block resizing. */
const PLAYHEAD_PX = 6;
const nearPlayhead = x => Math.abs(x - tx(S.playhead)) <= PLAYHEAD_PX;

/* Snap a time to the nearest segment, hold or ignore edge (or the ends of the recording). */
function snapToEdges(t, tol) {
  let best = t, bestD = tol;
  for (const e of [0, dur(), ...[...S.segs, ...S.holds, ...S.outer].flatMap(s => [s.start, s.end])]) {
    const d = Math.abs(t - e);
    if (d < bestD) { best = e; bestD = d; }
  }
  return best;
}

cv.addEventListener("mousedown", e => {
  if (S.recording || !dur() || e.button !== 0) return;
  const { x, y } = pos(e);
  const grabPlayhead = () => {
    const wasPlaying = S.playing;
    if (wasPlaying) stopPlayback();                      // resumes from the new spot on release
    S.drag = { type: "playhead", dx: tx(S.playhead) - x, wasPlaying, noSnap: e.altKey };
  };
  if (y < RULER) {
    if (nearPlayhead(x)) grabPlayhead();
    else S.drag = { type: "pan", x0: x, v0: { ...S.view } };
    return;
  }
  const h = hitTest(x, y);
  if (nearPlayhead(x) && (!h || h.part === "body")) { grabPlayhead(); return; }
  if (h) {
    select(h.seg.id);
    S.drag = { type: h.part === "body" ? "move" : "resize-" + h.part, seg: h.seg, orig: { ...h.seg },
               t0: xt(x), lim: limits(h.seg), before: snapshot(), noSnap: e.altKey };
  } else {
    const label = (y >= H - LANE_IGN || S.drawLabel === "ignore") ? "ignore" : S.drawLabel;
    S.drag = { type: "pre-create", x0: x, t0: xt(x), label, before: snapshot() };
  }
});

window.addEventListener("mousemove", e => {
  const { x, y } = pos(e), d = S.drag;
  S.hoverT = dur() && x >= 0 && x <= W ? clamp(xt(x), 0, dur()) : null;
  if (!d) {
    const h = !S.recording && dur() ? hitTest(x, y) : null;
    const onPlayhead = dur() && !S.recording && nearPlayhead(x) && (y < RULER || !h || h.part === "body");
    cv.style.cursor = !dur() || S.recording ? "default" : onPlayhead ? "col-resize" : y < RULER ? "grab" :
      h ? (h.part === "body" ? "move" : "ew-resize") : "crosshair";
    renderStatus(); return;
  }
  const snapT = SNAP_PX / W * span(), snap = (v, target) => (!d.noSnap && Math.abs(v - target) < snapT ? target : v);
  if (d.type === "playhead") {
    let t = clamp(xt(x + d.dx), Math.max(0, S.view.t0), Math.min(dur(), S.view.t1));   // stays in view
    if (!d.noSnap) t = snapToEdges(t, snapT);
    S.playhead = t; draw(); renderStatus();
    scrubTo(t);
  } else if (d.type === "pan") {
    const dt = -(x - d.x0) / W * (d.v0.t1 - d.v0.t0);
    setView(d.v0.t0 + dt, d.v0.t1 + dt);
  } else if (d.type === "pre-create") {
    if (Math.abs(x - d.x0) < DRAG_PX) return;
    const free = freeAround(d.t0, d.label);
    d.free = free;
    d.seg = { id: S.nextId++, start: d.t0, end: d.t0, label: d.label };
    S.segs.push(d.seg); d.type = "create"; select(d.seg.id);
    updateCreate(d, x, snap);
  } else if (d.type === "create") {
    updateCreate(d, x, snap);
  } else {
    const dt = xt(x) - d.t0, { lo, hi } = d.lim, o = d.orig, s = d.seg, len = o.end - o.start;
    if (d.type === "move") {
      let a = clamp(o.start + dt, lo, hi - len);
      const a1 = snap(a, lo), a2 = snap(a + len, hi) - len;
      a = a1 !== a ? a1 : a2 !== a ? a2 : a;
      s.start = clamp(a, lo, hi - len); s.end = s.start + len;
    } else if (d.type === "resize-start") {
      s.start = clamp(snap(o.start + dt, lo), lo, o.end - MIN_LEN);
    } else {
      s.end = clamp(snap(o.end + dt, hi), o.start + MIN_LEN, hi);
    }
    draw(); renderStatus();
  }
});

function updateCreate(d, x, snap) {
  const { lo, hi } = d.free, t = clamp(snap(snap(xt(x), lo), hi), lo, hi);
  d.seg.start = Math.min(d.t0, t); d.seg.end = Math.max(d.t0, t);
  draw(); renderStatus();
}

window.addEventListener("mouseup", () => {
  const d = S.drag; if (!d) return;
  S.drag = null;
  if (d.type === "playhead") {
    stopScrub();
    if (d.wasPlaying) play(S.playhead);                  // carry on playing from where it was dropped
  } else if (d.type === "pre-create") {                  // a click, not a drag
    S.sel = null; refreshPalette(); updateButtons();
    seek(clamp(d.t0, 0, dur()));
  } else if (d.type === "create") {
    if (d.seg.end - d.seg.start < MIN_LEN) { S.segs = S.segs.filter(s => s !== d.seg); S.sel = null; refreshPalette(); }
    commit(d.before);
  } else if (d.type !== "pan") {
    commit(d.before);
  }
  draw(); renderStatus();
});

cv.addEventListener("wheel", e => {
  if (!dur()) return;
  e.preventDefault();
  const { x } = pos(e);
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) panBy((e.deltaX || e.deltaY) / W);
  else {                                       // proportional to the scroll amount, so trackpads aren't over-sensitive
    const dy = e.deltaY * (e.deltaMode === 1 ? 33 : 1);
    zoomBy(Math.exp(clamp(dy, -150, 150) * WHEEL_ZOOM), xt(x));
  }
}, { passive: false });

/* ---------- playback ---------- */
const speed = () => clamp(parseFloat($("speed").value) || 1, 0.1, 4);
function playPos() { return S.range.from + (S.audioCtx.currentTime - S.ctxStart) * S.range.rate; }

function play(from, to) {
  if (!S.buffer) return;
  stopPlayback();
  S.audioCtx.resume();
  const rate = speed(), stretch = rate !== 1 && S.stretch;   // 1x plays the buffer directly; other speeds keep pitch
  let src;
  if (stretch) {
    src = { id: ++S.playId, stop() { S.stretch.port.postMessage({ cmd: "stop" }); }, onended: null };
  } else {
    src = S.audioCtx.createBufferSource();
    src.buffer = S.buffer; src.playbackRate.value = rate; src.connect(S.audioCtx.destination);
  }
  S.src = src; S.playing = true; S.ctxStart = S.audioCtx.currentTime;
  S.range = { from, to: to ?? dur(), sel: to != null ? S.sel : null, rate };
  src.onended = () => {
    if (S.src !== src) return;
    const r = S.range;
    S.src = null; S.playing = false;
    const s = r.sel !== null ? S.segs.find(o => o.id === r.sel) : null;
    if ($("loop").checked && s) { play(s.start, s.end); return; }
    S.playhead = r.to; updateButtons(); draw();
  };
  if (stretch) S.stretch.port.postMessage({ cmd: "start", id: src.id, from, to: to ?? dur(), rate });
  else if (to != null) src.start(0, from, Math.max(0.01, to - from)); else src.start(0, from);
  updateButtons(); requestAnimationFrame(tick);
}
/* Pitch-preserving speed change: a long-lived AudioWorklet (stretch-worklet.js) holds a copy of the audio. */
S.playId = 0;
async function setupStretch() {
  S.stretch = null;
  try {
    const ctx = S.audioCtx;
    if (!S.stretchNode) {
      await ctx.audioWorklet.addModule("/static/stretch-worklet.js");
      const node = new AudioWorkletNode(ctx, "stretch", { numberOfInputs: 0, outputChannelCount: [S.buffer.numberOfChannels] });
      node.connect(ctx.destination);
      node.port.onmessage = ({ data: m }) => { if (m.ended && S.src && S.src.id === m.id && S.src.onended) S.src.onended(); };
      S.stretchNode = node;
    }
    const channels = [];
    for (let c = 0; c < S.buffer.numberOfChannels; c++) channels.push(S.buffer.getChannelData(c).slice());
    S.stretchNode.port.postMessage({ cmd: "load", channels }, channels.map(a => a.buffer));
    S.stretch = S.stretchNode;
  } catch (e) { console.warn("pitch-preserving playback unavailable; speed will change pitch", e); }
}
function stopPlayback() {
  if (!S.src) return;
  const src = S.src;
  S.playhead = clamp(playPos(), 0, dur());
  S.src = null; S.playing = false; src.onended = null;
  try { src.stop(); } catch (e) { /* already stopped */ }
  updateButtons(); draw();
}
/* Scrubbing: while the playhead is dragged, play a short grain of audio at its
   position (restarted as it moves) so you can hear where you are. */
const SCRUB_GRAIN = 0.15, SCRUB_GRAIN_MIN = 0.05, SCRUB_GRAIN_ZOOM = 0.25, SCRUB_EVERY_MS = 35;
// Grain length scales with the visible span (a fraction of it), so zooming in makes scrubbing more precise.
const scrubGrain = () => clamp(span() * SCRUB_GRAIN_ZOOM, SCRUB_GRAIN_MIN, SCRUB_GRAIN);
let scrubSrc = null, scrubLast = 0, scrubT = null;
function scrubTo(t) {
  if (!S.buffer || !S.audioCtx) return;
  scrubT = t;
  const now = performance.now();
  if (now - scrubLast < SCRUB_EVERY_MS) return;
  scrubLast = now;
  stopScrub(0.01);
  const ctx = S.audioCtx, at = ctx.currentTime;
  ctx.resume();
  const src = ctx.createBufferSource(), gain = ctx.createGain();
  src.buffer = S.buffer; src.connect(gain); gain.connect(ctx.destination);
  const len = Math.min(scrubGrain(), dur());
  if (len <= 0.005) return;
  const from = clamp(t - len / 2, 0, dur() - len);       // centred on the playhead (shifted at the ends)
  gain.gain.setValueAtTime(0, at);                       // short fades avoid clicks
  gain.gain.linearRampToValueAtTime(1, at + 0.01);
  gain.gain.setValueAtTime(1, at + Math.max(0.01, len - 0.02));
  gain.gain.linearRampToValueAtTime(0, at + len);
  src.start(at, from, len);
  scrubSrc = { src, gain };
  src.onended = () => { if (scrubSrc && scrubSrc.src === src) scrubSrc = null; };
}
function stopScrub(fade = 0.02) {
  if (!scrubSrc) return;
  const { src, gain } = scrubSrc, at = S.audioCtx.currentTime;
  scrubSrc = null;
  try {
    gain.gain.cancelScheduledValues(at); gain.gain.setValueAtTime(gain.gain.value, at);
    gain.gain.linearRampToValueAtTime(0, at + fade); src.stop(at + fade);
  } catch (e) { /* already stopped */ }
}

function seek(t) {
  S.playhead = t;
  if (S.playing) play(t); else { follow(); draw(); }
}
function follow() {
  if (S.playhead > S.view.t1 - 0.05 * span() || S.playhead < S.view.t0) {
    const sp = span(); setView(S.playhead - 0.1 * sp, S.playhead + 0.9 * sp);
  }
}
function tick() {
  if (!S.playing) return;
  S.playhead = clamp(playPos(), 0, dur());
  follow(); draw();
  requestAnimationFrame(tick);
}
function togglePlay() { S.playing ? stopPlayback() : play(S.playhead >= dur() - 0.05 ? 0 : S.playhead); }
function playSelection() { const s = selSeg(); if (s) play(s.start, s.end); }

/* ---------- recording ---------- */
const CODE_LABEL = { KeyI: "inhale", KeyE: "exhale", KeyX: "ignore" };
const labelForCode = code => CODE_LABEL[code] || null;

function mark(label, down) {
  api("/api/record/mark", "POST", { label, down }).catch(err => setStatus("Could not send key: " + err.message));
}
/* While recording only I (inhale) and E (exhale) mark; holds are inferred later. */
function recordKey(e, down) {
  const label = labelForCode(e.code);
  if (label !== "inhale" && label !== "exhale") return;
  if (down && (e.ctrlKey || e.metaKey || e.altKey)) return;     // leave shortcuts alone
  e.preventDefault();
  if (down) {
    if (e.repeat || S.held.has(label)) return;
    S.held.add(label); mark(label, true);
  } else if (S.held.delete(label)) mark(label, false);
  renderStatus();
}
window.addEventListener("blur", () => {                 // never leave a key stuck down
  if (S.recording && S.held.size) { S.held.clear(); mark(null, false); renderStatus(); }
});

/* Poll the server for the waveform of the last few seconds and the keys held.
   The clock comes from the audio clock, so it is the time labels are stamped on. */
async function pollLive() {
  if (!S.recording || S.liveBusy) return;
  S.liveBusy = true;
  try {
    const L = await api(`/api/record/live?seconds=${LIVE_WINDOW}&bins=${Math.max(100, Math.round(W))}`);
    if (!S.recording) return;
    S.live = L; S.view = { t0: L.t - LIVE_WINDOW, t1: L.t };
    const m = Math.floor(L.t / 60);
    $("recStatus").textContent = `${m}:${(L.t - m * 60).toFixed(1).padStart(4, "0")}`;
    draw();
  } catch (e) { /* a missed poll is harmless */ }
  finally { S.liveBusy = false; }
}
function startLive() {
  S.live = null;
  S.view = { t0: -LIVE_WINDOW, t1: 0 };
  clearInterval(S.recTimer); S.recTimer = setInterval(pollLive, 100);
  pollLive();
}
function stopLive() { clearInterval(S.recTimer); S.recTimer = null; S.live = null; }

async function toggleRecording() {
  const btn = $("recBtn");
  try {
    if (!S.recording) {
      await api("/api/record/start", "POST");
      S.recording = true; S.held.clear();
      btn.textContent = "■ Stop"; btn.classList.add("on");
      startLive(); btn.blur(); draw();
    } else {
      const lag = Math.max(0, parseFloat($("lag").value) || 0);
      btn.disabled = true;
      await api("/api/record/stop", "POST", { lag_start: lag, lag_end: lag, hold_min: holdMin() });
      S.recording = false; S.held.clear(); stopLive();
      btn.classList.remove("on"); btn.textContent = "● Record"; $("recStatus").textContent = "";
      await loadRecording();
      setStatus("Draft labels were made from your keys and saved. Adjust them and press Save.", 10000);
    }
  } catch (e) {
    btn.disabled = false;
    showProblems([e.message, ...e.problems]);
    if (S.recording && /not recording/.test(e.message)) { S.recording = false; stopLive(); draw(); }
  }
}

/* ---------- keyboard ---------- */
window.addEventListener("keydown", e => {
  const tag = e.target.tagName;
  if (S.recording) { recordKey(e, true); return; }       // even if the gain box has focus
  if (tag === "INPUT" && e.target.type !== "checkbox") return;
  if (e.ctrlKey || e.metaKey) {
    const k = e.key.toLowerCase();
    if (k === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    else if (k === "y") { e.preventDefault(); redo(); }
    else if (k === "s") { e.preventDefault(); save(); }
    return;
  }
  if (!dur()) return;
  const label = e.altKey ? null : labelForCode(e.code);
  if (label) { e.preventDefault(); pickLabel(label); return; }
  switch (e.key) {
    case "Delete": case "Backspace": e.preventDefault(); deleteSel(); break;
    case "s": case "S": splitAtPlayhead(); break;
    case "m": case "M": mergeNext(); break;
    case " ": e.preventDefault(); if (tag === "BUTTON") e.target.blur(); togglePlay(); break;
    case "Enter": e.preventDefault(); playSelection(); break;
    case "Escape": select(null); break;
    case "ArrowLeft": e.preventDefault(); panBy(-0.1); break;
    case "ArrowRight": e.preventDefault(); panBy(0.1); break;
    case "+": case "=": zoomBy(0.8, (S.view.t0 + S.view.t1) / 2); break;
    case "-": case "_": zoomBy(1.25, (S.view.t0 + S.view.t1) / 2); break;
    case "Home": setView(0, dur()); break;
  }
});
window.addEventListener("keyup", e => { if (S.recording) recordKey(e, false); });

function pickLabel(label) {
  if (selSeg()) relabelSel(label); else { S.drawLabel = label; refreshPalette(); setStatus("Drag in empty space to add: " + NAMES[label], 3000); }
}

/* ---------- toolbar ---------- */
function buildPalette() {
  const box = $("palette");
  LABELS.forEach(l => {
    const b = document.createElement("button");
    b.className = "chip"; b.dataset.label = l; b.title = "Key " + KEYS[l];
    b.innerHTML = `<i style="background:var(--${l})"></i>${KEYS[l]} ${NAMES[l]}`;
    b.addEventListener("click", () => { if (!S.recording) pickLabel(l); b.blur(); });
    box.appendChild(b);
  });
}
function refreshPalette() {
  const active = selSeg() ? selSeg().label : S.drawLabel;
  for (const b of $("palette").children) b.classList.toggle("active", b.dataset.label === active);
}
function updateButtons() {
  const has = !!dur(), s = selSeg();
  $("undoBtn").disabled = !S.undo.length; $("redoBtn").disabled = !S.redo.length;
  $("delBtn").disabled = !s; $("splitBtn").disabled = !s; $("mergeBtn").disabled = !s;
  $("saveBtn").disabled = !has; $("playBtn").disabled = !has;
  $("playBtn").innerHTML = S.playing ? "&#9632; Stop" : "&#9654; Play";
  for (const id of ["zoomIn", "zoomOut", "zoomAll"]) $(id).disabled = !has;
}

$("speed").addEventListener("change", () => {             // apply immediately if playing
  $("speed").value = speed();
  if (S.playing) { const r = S.range, t = clamp(playPos(), 0, dur()); play(t, r.sel !== null ? r.to : undefined); }
});
$("playBtn").onclick =() => { togglePlay(); $("playBtn").blur(); };
$("undoBtn").onclick = undo; $("redoBtn").onclick = redo;
$("delBtn").onclick = deleteSel; $("splitBtn").onclick = splitAtPlayhead; $("mergeBtn").onclick = mergeNext;
$("saveBtn").onclick = save; $("recBtn").onclick = toggleRecording;
$("liveGain").addEventListener("input", draw);
let holdTimer = null;
$("holdMin").addEventListener("input", () => {            // re-infer holds as the length changes
  if (!dur() || holdMin() < 0.1) return;
  S.dirty = true; clearTimeout(holdTimer); holdTimer = setTimeout(refreshHolds, 200); renderStatus();
});
$("zoomIn").onclick = () => zoomBy(0.8, (S.view.t0 + S.view.t1) / 2);
$("zoomOut").onclick = () => zoomBy(1.25, (S.view.t0 + S.view.t1) / 2);
$("zoomAll").onclick = () => setView(0, dur());
new ResizeObserver(resize).observe(document.querySelector("main"));   // window or help panel resized
window.addEventListener("beforeunload", e => { if (S.dirty || S.recording) { e.preventDefault(); e.returnValue = ""; } });

/* ---------- loading ---------- */
async function loadRecording() {
  S.info = await api("/api/info");
  const buf = await (await fetch("/api/audio")).arrayBuffer();
  S.audioCtx = S.audioCtx || new AudioContext();
  S.buffer = await S.audioCtx.decodeAudioData(buf);
  await setupStretch();
  const l = await api("/api/labels");
  S.segs = l.segments.map(s => ({ id: S.nextId++, start: s.start, end: s.end, label: s.label }));
  S.holds = l.holds; S.outer = l.outer;
  showProblems(l.problems, l.notice);
  S.undo = []; S.redo = []; S.dirty = false; S.sel = null; S.playhead = 0; S.peaks = null;
  S.gain = HEADROOM / Math.max(S.info.peak, MIN_PEAK);   // fill most of the height, with headroom
  $("title").textContent = `${S.info.name}  →  ${S.info.labels_file}`;
  if (S.info.mode === "record") {
    $("recBtn").disabled = true; $("lag").disabled = true;
    $("recBtn").title = "Restart the server with a new --record name to record again";
  }
  S.view = { t0: 0, t1: Math.min(dur(), 30) };
  refreshPalette(); updateButtons(); requestPeaks(); draw(); renderStatus();
}

async function init() {
  buildPalette();
  S.info = await api("/api/info");
  $("recBox").hidden = S.info.mode !== "record";
  $("lag").value = S.info.default_lag;
  $("holdMin").value = S.info.hold_min;
  if (S.info.duration > 0) await loadRecording();
  else {
    if (S.info.recording) {            // page was reloaded during a recording
      S.recording = true; $("recBtn").textContent = "■ Stop"; $("recBtn").classList.add("on");
      startLive();
    }
    refreshPalette(); updateButtons();
  }
  resize();
  setInterval(renderStatus, 1000);
}

init().catch(e => { $("status").textContent = "Could not start: " + e.message; });
