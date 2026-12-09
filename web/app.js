// TinyML Machine Health Monitor - browser demo console.
// Talks to the ESP32 directly over USB with Web Serial (Chrome/Edge). The ESP32 does all the
// computing; this page only sends held-out recordings (STREAM mode) or commands and draws results.
"use strict";

const COL = { HEALTHY: "#0aac23", WATCH: "#fbb315", WARNING: "#f18a59", CRITICAL: "#dc3c3d", NONE: "#666" };
const TIERS = ["HEALTHY", "WATCH", "WARNING", "CRITICAL"];
const S = {
  man: null, tab: "demo", port: null, writer: null, reader: null, connected: false, info: null, status: null,
  waiters: [], preds: [], events: [], scoreFrom: 0, wave: [], playing: false, stop: false, current: null,
  streamPreds: [], offTimer: null, simulated: false,
};
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pretty = (s) => (s ? String(s).replace(/_/g, " ") : "—");

// ------------------------------------------------------------------ data
async function loadManifest() {
  S.man = await (await fetch("data/manifest.json")).json();
  const groups = groupRecordings(S.man.recordings);
  for (const [gs, rs] of [["sel-group", "sel-rec"], ["sel-group-off", "sel-rec-off"]]) {
    const g = $(gs);
    g.innerHTML = Object.keys(groups).map((k) => `<option>${k}</option>`).join("");
    const fill = () => { $(rs).innerHTML = groups[g.value].map((r) => `<option value="${r.id}">${r.title}</option>`).join(""); };
    g.onchange = fill; fill();
  }
  S.groups = groups;
}
function groupName(r) {
  if (r.label === "NORMAL") return "Normal";
  if (r.label.startsWith("ANOMALY")) return "Unseen bearing fault (never trained)";
  return `${r.label[0] + r.label.slice(1).toLowerCase()} ${r.size}`;
}
function groupRecordings(recs) {
  const g = {};
  for (const r of recs) (g[groupName(r)] = g[groupName(r)] || []).push(r);
  const num = (k) => parseFloat((k.match(/([\d.]+)\s*(g|mm)$/) || [0, 0])[1]);
  const order = Object.keys(g).sort((a, b) => (a.startsWith("Unseen") - b.startsWith("Unseen")) ||
    ((a !== "Normal") - (b !== "Normal")) || a.split(" ")[0].localeCompare(b.split(" ")[0]) || num(a) - num(b));
  const out = {};
  for (const k of order) out[k] = g[k].sort((a, b) => a.rot_hz - b.rot_hz);
  return out;
}
const recById = (id) => S.man.recordings.find((r) => r.id === id);
async function loadCounts(rec) {
  if (!rec._counts) rec._counts = new Int16Array(await (await fetch("data/" + rec.file)).arrayBuffer());
  return rec._counts;
}
function trueLevel(rec) { return rec.label === "NORMAL" ? 0 : rec.label.startsWith("ANOMALY") ? null : rec.severity; }
function tierOf(level) {
  const h = S.man.health; const e = [h.watch, h.warning, h.critical]; let t = 0;
  e.forEach((x, i) => { if (level >= x) t = i + 1; }); return TIERS[t];
}
function sevText(label, sev) {
  const fs = S.man.full_scale[label];
  return fs ? `${Math.round(sev * 100)}%  (≈ ${(sev * fs[0]).toFixed(1)} ${fs[1]})` : `${Math.round(sev * 100)}%`;
}
function addEvent(kind, detail) {
  S.events.unshift({ t: new Date().toLocaleTimeString(), kind, detail });
  S.events = S.events.slice(0, 40);
}

// ------------------------------------------------------------------ serial
async function connect() {
  if (!("serial" in navigator)) { alert("This browser has no Web Serial. Use Chrome or Edge on a laptop/desktop."); return; }
  try {
    const port = await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x10c4 }, { usbVendorId: 0x1a86 },
      { usbVendorId: 0x303a }, { usbVendorId: 0x0403 }] });
    await port.open({ baudRate: 921600, bufferSize: 1 << 16 });
    try { await port.setSignals({ dataTerminalReady: false, requestToSend: false }); } catch (e) { /* some adapters */ }
    S.port = port; S.writer = port.writable.getWriter(); S.connected = true;
    readLoop();
    $("conn-info").textContent = "connecting… (the board restarts, ~2 s)";
    await sleep(1800);
    S.info = await request("INFO", (m) => m.type === "info", 2500, 4);
    if (!S.info) throw new Error("no reply to INFO - is the v2 firmware flashed and the right port chosen?");
    const mismatch = S.info.model_version !== S.man.model_version;
    addEvent("Connected", `fw ${S.info.firmware_version} · ${S.info.backend} · model ${S.info.model_version}` +
      (mismatch ? " (differs from the website's data - re-flash or re-export)" : ""));
  } catch (e) { addEvent("Connect failed", e.message); await disconnect(); }
}
async function disconnect() {
  S.stop = true;
  try { if (S.reader) await S.reader.cancel(); } catch (e) {}
  try { if (S.writer) S.writer.releaseLock(); } catch (e) {}
  try { if (S.port) await S.port.close(); } catch (e) {}
  S.port = S.writer = S.reader = null; S.connected = false; S.info = null; S.playing = false;
}
async function readLoop() {
  const dec = new TextDecoder(); let buf = "";
  while (S.port && S.port.readable) {
    S.reader = S.port.readable.getReader();
    try {
      for (;;) {
        const { value, done } = await S.reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) { handleLine(buf.slice(0, i).trim()); buf = buf.slice(i + 1); }
        if (buf.length > 1 << 16) buf = "";
      }
    } catch (e) { addEvent("Serial", e.message); } finally { try { S.reader.releaseLock(); } catch (e) {} }
    if (!S.connected) break;
  }
}
function checksumOk(line) {
  const k = line.lastIndexOf("*"); if (k < 0) return false;
  let x = 0; for (let i = 0; i < k; i++) x ^= line.charCodeAt(i);
  return parseInt(line.slice(k + 1), 16) === x;
}
function handleLine(line) {
  if (line.startsWith("R,")) {
    if (S.tab === "live" && checksumOk(line)) {
      const p = line.slice(0, line.lastIndexOf("*")).split(","); const n = +p[2];
      for (let i = 0; i < n; i++) S.wave.push([+p[3 + 3 * i] * S.man.lsb_g, +p[4 + 3 * i] * S.man.lsb_g, +p[5 + 3 * i] * S.man.lsb_g]);
      if (S.wave.length > 4096) S.wave = S.wave.slice(-4096);
    }
    return;
  }
  if (!line.startsWith("{")) return;
  let m; try { m = JSON.parse(line); } catch (e) { return; }
  for (let i = 0; i < S.waiters.length; i++) {
    if (S.waiters[i].pred(m)) { S.waiters[i].resolve(m); S.waiters.splice(i, 1); return; }
  }
  if (m.type === "prediction") {
    if (m.source === "esp32-stream") { S.streamPreds.push(m); return; }
    if (S.tab === "live") pushPred(m, null);
  } else if (m.type === "status") S.status = m;
  else if (m.type === "info") S.info = m;
  else if (m.type === "learn") addEvent("Baseline", m.state + (m.threshold ? ` · threshold ${m.threshold.toFixed(2)}` : ""));
  else if (m.type === "selftest") addEvent("Self-test", `${m.pass ? "PASS" : "FAIL"} ${m.passed}/${m.vectors} (${m.backend})`);
  else if (m.type === "error") addEvent("Device error", m.msg);
}
async function send(text) { if (S.writer) await S.writer.write(new TextEncoder().encode(text)); }
function waitFor(pred, ms) {
  return new Promise((resolve) => {
    const w = { pred, resolve }; S.waiters.push(w);
    setTimeout(() => { const i = S.waiters.indexOf(w); if (i >= 0) { S.waiters.splice(i, 1); resolve(null); } }, ms);
  });
}
async function request(cmd, pred, ms, tries = 1) {
  for (let i = 0; i < tries; i++) {
    const p = waitFor(pred, ms); await send(cmd + "\n"); const m = await p; if (m) return m;
  }
  return null;
}
function streamLine(counts, a, b) {
  let s = "S," + (b - a);
  for (let i = a; i < b; i++) s += "," + counts[3 * i] + "," + counts[3 * i + 1] + "," + counts[3 * i + 2];
  let x = 0; for (let i = 0; i < s.length; i++) x ^= s.charCodeAt(i);
  return s + "*" + x.toString(16).toUpperCase().padStart(2, "0") + "\n";
}

// Hardware-in-the-loop: stream one recording into the ESP32; its predictions arrive asynchronously.
async function streamRecording(rec, realtime) {
  const counts = await loadCounts(rec);
  const n = counts.length / 3, fs = S.man.sample_rate_hz, CH = 48;
  S.streamPreds = [];
  const ack = await request("STREAM BEGIN " + rec.id, (m) => m.type === "stream" && m.event === "begin", 3000, 2);
  if (!ack) throw new Error("no STREAM BEGIN acknowledgement");
  const win = ack.window, hop = ack.hop, limit = Math.min(ack.capacity - 512, 3072);
  const expected = n < win ? 0 : Math.floor((n - win) / hop) + 1;
  let sent = 0, consumed = 0, got = 0, tLast = performance.now();
  const t0 = performance.now();
  S.current = rec;
  while (got < expected && !S.stop) {
    while (sent < n && sent + CH - consumed <= limit) {
      if (realtime && sent >= win && sent + CH > ((performance.now() - t0) / 1000) * fs + win) break;
      const b = Math.min(sent + CH, n);
      await send(streamLine(counts, sent, b));
      for (let i = sent; i < b; i++) S.wave.push([counts[3 * i] * S.man.lsb_g, counts[3 * i + 1] * S.man.lsb_g, counts[3 * i + 2] * S.man.lsb_g]);
      if (S.wave.length > 4096) S.wave = S.wave.slice(-4096);
      sent = b;
    }
    while (S.streamPreds.length) {
      const m = S.streamPreds.shift(); got++; tLast = performance.now();
      consumed = m.stream_pos - win + hop; pushPred(m, rec);
    }
    if (performance.now() - tLast > 4000 && sent >= n) throw new Error(`stream stalled (${got}/${expected})`);
    await sleep(realtime ? 15 : 3);
  }
  const end = await request("STREAM END", (m) => m.type === "stream" && m.event === "end", 2000);
  if (end && (end.overflows || end.bad_lines)) addEvent("Stream warning", `lost lines: ${end.overflows} overflow, ${end.bad_lines} bad`);
}
async function playList(list, realtime) {
  if (!S.connected) { alert("Connect the ESP32 first (or use the 'No board' tab)."); return; }
  if (S.playing) { S.stop = true; await sleep(300); }
  S.playing = true; S.stop = false;
  try {
    for (const rec of list) { if (S.stop) break; addEvent("Streaming", rec.title); await streamRecording(rec, realtime); }
  } catch (e) { addEvent("Stream error", e.message); }
  S.playing = false; S.current = null;
}
const storyList = () => S.man.story.map(recById).filter(Boolean);

// ------------------------------------------------------------------ predictions
function pushPred(m, rec) {
  const last = S.preds.length ? S.preds[S.preds.length - 1].m : null;
  S.preds.push({ m, rec }); if (S.preds.length > 600) { S.preds.shift(); S.scoreFrom = Math.max(0, S.scoreFrom - 1); }
  if (last && last.tier !== m.tier) addEvent("Tier change", `${last.tier} → ${m.tier} (${pretty(m.condition)})`);
}
// offline replay of recorded ESP32 outputs (no board)
function offlinePlay(list) {
  offlineStop();
  const queue = [];
  for (const rec of list) for (const d of rec.device) queue.push({ rec, d });
  if (!queue.length) { addEvent("Replay", "no recorded device outputs for this selection"); return; }
  S.playing = true; let k = 0;
  const hop = S.man.hop, fs = S.man.sample_rate_hz;
  addEvent("Replay (recorded)", list.map((r) => r.title.split(" @")[0]).join(" → "));
  const step = async () => {
    if (k >= queue.length) { offlineStop(); return; }
    const { rec, d } = queue[k++];
    S.current = rec;
    const counts = await loadCounts(rec); const w = (k - 1) - queue.findIndex((q) => q.rec === rec);
    const end = Math.min(counts.length / 3, S.man.window + w * hop);
    S.wave = []; for (let i = Math.max(0, end - S.man.window); i < end; i++) S.wave.push([counts[3 * i] * S.man.lsb_g, counts[3 * i + 1] * S.man.lsb_g, counts[3 * i + 2] * S.man.lsb_g]);
    const names = S.man.class_names; const ci = names.indexOf(d.c);
    pushPred({ predicted_class: d.c, condition: d.u ? "UNKNOWN" : d.c, severity: d.s, anomaly_score: d.a, is_anomaly: d.u,
      tier: d.t, health: d.h, rot_hz: d.r, total_ms: d.ms, anomaly_threshold: null, recorded: true,
      probabilities: names.map((_, i) => (i === ci ? 1 : 0)), inference_location: "esp32 (recorded)" }, rec);
    S.offTimer = setTimeout(step, (hop / fs) * 1000);
  };
  step();
}
function offlineStop() { if (S.offTimer) clearTimeout(S.offTimer); S.offTimer = null; S.playing = false; }

// ------------------------------------------------------------------ rendering
function render() {
  if (!S.man) return;
  const b = [];
  if (S.tab === "offline") b.push('<span class="badge rec">RECORDED ESP32 OUTPUTS · NOT LIVE</span>');
  else b.push(`<span class="badge ${S.connected ? "ok" : "warn"}">${S.connected ? "ESP32 CONNECTED" : "ESP32 NOT CONNECTED"}</span>`);
  if (S.tab === "demo") b.push('<span class="badge ok">INPUT: HELD-OUT RIG RECORDINGS → USB → ESP32</span>');
  if (S.tab === "live") b.push('<span class="badge ok">INPUT: ADXL345 ON THE BOARD</span>');
  b.push(`<span class="badge">INFERENCE: ON THE ESP32</span>`, `<span class="badge">MODEL ${S.man.model_version} · INT8 ${S.man.int8_bytes} B</span>`);
  $("badges").innerHTML = b.join("");
  $("btn-connect").disabled = S.connected; $("btn-disconnect").disabled = !S.connected;
  $("conn-info").textContent = S.info ? `fw ${S.info.firmware_version} · ${S.info.backend} · ${S.info.sample_rate_hz} Hz · sensor ${S.info.sensor_status} · heap ${S.info.free_heap} B` : "";
  if (S.tab === "results") return;
  const last = S.preds.length ? S.preds[S.preds.length - 1] : null;
  renderHealth(last && last.m); renderTruth(last); renderScore();
  drawHealth(); drawSpectrum(last && last.m); drawAnom(); renderProbs(last && last.m);
  $("events").innerHTML = S.events.map((e) => `<div><span>${e.t}</span><b>${e.kind}</b> ${e.detail}</div>`).join("") || '<div class="note">No events yet.</div>';
  if (last) {
    const m = last.m;
    $("foot").textContent = m.recorded ? `Recorded ESP32 output · total ${m.total_ms} ms per window on the chip.` :
      `Last window on the ESP32: DSP ${(+m.dsp_ms).toFixed(2)} ms · INT8 net ${(+m.inference_ms).toFixed(3)} ms · K-means ${(+m.anomaly_ms).toFixed(3)} ms · total ${(+m.total_ms).toFixed(2)} ms (budget 320 ms).`;
  }
}
function renderHealth(m) {
  const el = $("card-health");
  if (!m) { el.style.setProperty("--tc", "#555"); el.innerHTML = '<div class="lbl">Machine health</div><div class="note" style="margin-top:12px">Waiting for the device…</div>'; return; }
  const col = COL[m.tier] || "#666"; el.style.setProperty("--tc", col);
  const cond = m.condition || m.final_state; const fault = S.man.full_scale[cond] !== undefined;
  el.innerHTML = `<div class="lbl">Machine health · decided ${m.recorded ? "by the ESP32 (recorded)" : "on the ESP32"}</div>
    <div class="tier-name">${m.tier}</div><div class="health"><b>${m.health}</b> / 100</div>
    <div class="bar"><div style="width:${m.health}%"></div></div><div class="cond">${pretty(cond)}</div>
    <div class="kv"><div class="k">severity</div><div class="v">${fault ? sevText(cond, m.severity) : "—"}</div>
    <div class="k">fault type</div><div class="v">${pretty(m.predicted_class)}${m.confidence ? ` (${Math.round(m.confidence * 100)}%)` : ""}</div>
    <div class="k">shaft speed</div><div class="v">${(+m.rot_hz).toFixed(1)} Hz · ${Math.round(m.rot_hz * 60)} rpm</div>
    ${m.top_feature ? `<div class="k">why</div><div class="v">${pretty(m.top_feature)} ${m.top_sigma >= 0 ? "+" : ""}${(+m.top_sigma).toFixed(1)}σ</div>` : ""}</div>`;
}
function renderTruth(last) {
  const el = $("card-truth");
  if (S.tab === "live") {
    const m = last ? last.m : {};
    el.innerHTML = `<div class="lbl">On-device learned baseline</div><div class="big">${m.baseline || "—"}</div>
      <div class="kv"><div class="k">learning</div><div class="v">${m.learn_progress ?? 0}%</div>
      <div class="k">deviation / threshold</div><div class="v">${(m.baseline_ratio ?? 0).toFixed(2)} ${m.baseline_ratio > 1 ? "(changed!)" : ""}</div>
      <div class="k">vibration</div><div class="v">${m.still ? "none (still)" : m.still === false ? "present" : "—"}</div>
      <div class="k">sample rate</div><div class="v">${S.status ? S.status.sample_rate_hz.toFixed(1) + " Hz (measured)" : "—"}</div></div>
      <div class="note" style="margin-top:8px">LEARN: the chip computes mean/σ of its 31 features over 40 windows, then calibrates its own threshold on 20 more (~19 s), stores it in flash. Afterwards any change raises the tier. Also on the board: long-press BOOT.</div>`;
    return;
  }
  const rec = (last && last.rec) || S.current;
  if (!rec) { el.innerHTML = '<div class="lbl">Ground truth</div><div class="note" style="margin-top:12px">Play a recording.</div>'; return; }
  const m = last && last.rec === rec ? last.m : null;
  const unseen = rec.label.startsWith("ANOMALY"); const tl = trueLevel(rec); const tt = tl === null ? null : tierOf(tl);
  const okC = m ? (unseen ? m.is_anomaly : m.predicted_class === rec.label) : false;
  const okT = m ? (unseen ? m.tier !== "HEALTHY" : m.tier === tt) : false;
  const mark = (ok) => `<span class="${ok ? "ok" : "bad"}">${ok ? "✔" : "✘"}</span>`;
  el.innerHTML = `<div class="lbl">Ground truth of this recording (held out of training)</div>
    <div class="big">${unseen ? "UNSEEN " + pretty(rec.fault) : pretty(rec.label)}</div>
    <div class="kv"><div class="k">fault size</div><div class="v">${rec.label === "NORMAL" || unseen ? "—" : `${rec.size} (${Math.round(rec.severity * 100)}%)`}</div>
    <div class="k">true tier</div><div class="v">${tt || "anything but HEALTHY"}</div>
    <div class="k">tachometer</div><div class="v">${rec.rot_hz.toFixed(1)} Hz · ${Math.round(rec.rot_hz * 60)} rpm</div>
    <div class="k">device: type</div><div class="v">${m ? mark(okC) + (unseen && okC ? " flagged UNKNOWN" : "") : "…"}</div>
    <div class="k">device: tier</div><div class="v">${m ? mark(okT) : "…"}</div></div>
    <div class="note" style="margin-top:6px">${rec.id}</div>`;
}
function renderScore() {
  const el = $("card-score");
  const rows = S.preds.slice(S.scoreFrom).filter((p) => p.rec);
  const known = rows.filter((p) => !p.rec.label.startsWith("ANOMALY")), unk = rows.filter((p) => p.rec.label.startsWith("ANOMALY"));
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const acc = mean(known.map((p) => +(p.m.predicted_class === p.rec.label)));
  const tacc = mean(known.map((p) => +(p.m.tier === tierOf(trueLevel(p.rec)))));
  const flt = known.filter((p) => p.rec.label !== "NORMAL");
  const mae = mean(flt.map((p) => Math.abs(p.m.severity - p.rec.severity)));
  const det = mean(unk.map((p) => +p.m.is_anomaly));
  const lat = mean(S.preds.slice(-30).map((p) => +p.m.total_ms));
  const f = (v, pct = true) => (v === null ? "—" : pct ? (100 * v).toFixed(1) + " %" : v.toFixed(3));
  const d = S.man.device_eval || {};
  el.innerHTML = `<div class="lbl">Live scoreboard · ${rows.length} windows</div><div class="kv">
    <div class="k">fault-type accuracy</div><div class="v">${f(acc)}</div><div class="k">tier accuracy</div><div class="v">${f(tacc)}</div>
    <div class="k">severity MAE</div><div class="v">${f(mae, false)}</div><div class="k">unseen faults flagged</div><div class="v">${f(det)}</div>
    <div class="k">latency / window</div><div class="v">${lat === null ? "—" : lat.toFixed(2) + " ms on the ESP32"}</div></div>
    <div class="note" style="margin-top:8px">Full evaluation on the ESP32 (${d.recordings} held-out recordings): accuracy ${f(d.class_accuracy)}, tier within one ${f(d.tier_within_one)}, unseen flagged ${f(d.unknown_fault_detection_rate)} - see Results.</div>`;
}
function renderProbs(m) {
  if (!m || !m.probabilities) { $("probs").innerHTML = '<div class="note">—</div>'; return; }
  $("probs").innerHTML = S.man.class_names.map((n, i) => `<div class="pb"><div>${pretty(n)}</div><div class="t"><div style="width:${(100 * m.probabilities[i]).toFixed(1)}%"></div></div><div>${Math.round(100 * m.probabilities[i])}%</div></div>`).join("") +
    (m.recorded ? '<div class="note">recorded run: only the winning class was stored</div>' : "");
}
function canvasCtx(id) {
  const cv = $(id), w = cv.clientWidth, h = cv.height; if (cv.width !== w) cv.width = w;
  const c = cv.getContext("2d"); c.clearRect(0, 0, w, h); c.font = "11px system-ui"; return [c, w, h];
}
function drawHealth() {
  const [c, w, h] = canvasCtx("cv-health"); const H = S.man.health;
  const L = 34, T = 8, B = 20, ph = h - T - B, pw = w - L - 64; const y = (v) => T + ph * (1 - v / 100);
  const edges = [0, H.watch, H.warning, H.critical, 1];
  TIERS.forEach((t, i) => {
    c.fillStyle = COL[t] + "22"; const y0 = y(100 * (1 - edges[i])), y1 = y(100 * (1 - edges[i + 1]));
    c.fillRect(L, y0, pw, y1 - y0); c.fillStyle = COL[t]; c.fillText(t, L + pw + 6, (y0 + y1) / 2 + 4);
  });
  c.fillStyle = "#9c9c9c"; [0, 50, 100].forEach((v) => c.fillText(v, 6, y(v) + 4));
  const pts = S.preds.slice(-80); if (!pts.length) return; const x = (i) => L + (pw * i) / Math.max(79, pts.length - 1);
  c.setLineDash([5, 4]); c.strokeStyle = "#338ced"; c.lineWidth = 1.5; c.beginPath(); let started = false;
  pts.forEach((p, i) => { const tl = p.rec ? trueLevel(p.rec) : null; if (tl === null) { started = false; return; }
    const yy = y(100 * (1 - tl)); if (!started) { c.moveTo(x(i), yy); started = true; } else c.lineTo(x(i), yy); });
  c.stroke(); c.setLineDash([]);
  c.strokeStyle = "#efefef"; c.lineWidth = 2; c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(x(i), y(p.m.health)) : c.moveTo(x(i), y(p.m.health)))); c.stroke();
  pts.forEach((p, i) => { c.fillStyle = COL[p.m.tier] || "#666"; c.beginPath(); c.arc(x(i), y(p.m.health), 3, 0, 7); c.fill(); });
}
function fftMag(re) { // radix-2 in place on (re, im); returns |X| one-sided
  const n = re.length, im = new Float64Array(n);
  for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; } }
  for (let len = 2; len <= n; len <<= 1) { const a = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) for (let k = 0; k < len / 2; k++) {
      const wr = Math.cos(a * k), wi = Math.sin(a * k), ur = re[i + k], ui = im[i + k];
      const vr = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi, vi = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
      re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi; } }
  const out = new Float64Array(n / 2 + 1); for (let k = 0; k <= n / 2; k++) out[k] = Math.hypot(re[k], im[k]); return out;
}
function drawSpectrum(m) {
  const [c, w, h] = canvasCtx("cv-spec"); const N = S.man.window, fs = S.man.sample_rate_hz;
  const L = 40, T = 8, B = 20, pw = w - L - 10, ph = h - T - B, FMAX = 800;
  c.fillStyle = "#9c9c9c"; [0, 200, 400, 600, 800].forEach((f) => c.fillText(f + " Hz", L + (pw * f) / FMAX - 12, h - 5));
  if (S.wave.length < N / 2) return;
  const wv = S.wave.slice(-N); const P = new Float64Array(N / 2 + 1);
  for (let a = 0; a < 3; a++) { const re = new Float64Array(N); let mu = 0; wv.forEach((s) => (mu += s[a])); mu /= wv.length;
    wv.forEach((s, i) => (re[i + N - wv.length] = (s[a] - mu) * (0.5 - 0.5 * Math.cos((2 * Math.PI * (i + N - wv.length)) / N))));
    const mag = fftMag(re); for (let k = 0; k <= N / 2; k++) P[k] += (2 * mag[k] / (N / 2)) ** 2; }
  const kmax = Math.floor((FMAX * N) / fs); let lo = Infinity, hi = -Infinity; const db = [];
  for (let k = 1; k <= kmax; k++) { const v = Math.log10(Math.sqrt(P[k]) + 1e-6); db.push(v); lo = Math.min(lo, v); hi = Math.max(hi, v); }
  lo = Math.max(lo, hi - 4);
  c.strokeStyle = "#338ced"; c.fillStyle = "#338ced22"; c.lineWidth = 1.4; c.beginPath(); c.moveTo(L, T + ph);
  db.forEach((v, i) => c.lineTo(L + (pw * (i + 1)) / kmax, T + ph * (1 - (Math.max(v, lo) - lo) / (hi - lo + 1e-9))));
  c.lineTo(L + pw, T + ph); c.fill(); c.stroke();
  if (m && m.rot_hz > 0) [[1, "#fbb315"], [2, "#f18a59"], [3, "#8a8a8a"]].forEach(([k, col]) => {
    const xx = L + (pw * k * m.rot_hz) / FMAX; c.strokeStyle = col; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(xx, T); c.lineTo(xx, T + ph); c.stroke(); c.setLineDash([]);
    c.fillStyle = col; c.fillText(k + "×", xx + 3, T + 10); });
}
function drawAnom() {
  const [c, w, h] = canvasCtx("cv-anom"); const pts = S.preds.slice(-80).map((p) => p.m); if (!pts.length) return;
  const thr = pts.find((m) => m.anomaly_threshold)?.anomaly_threshold || 4.1;
  const L = 30, T = 6, B = 6, pw = w - L - 6, ph = h - T - B;
  const ys = pts.map((m) => Math.log10(Math.max(0.3, m.anomaly_score))); const lo = Math.log10(0.3), hi = Math.max(Math.log10(thr * 4), ...ys);
  const y = (v) => T + ph * (1 - (v - lo) / (hi - lo)); const x = (i) => L + (pw * i) / Math.max(79, pts.length - 1);
  c.setLineDash([5, 4]); c.strokeStyle = "#9c9c9c"; c.beginPath(); c.moveTo(L, y(Math.log10(thr))); c.lineTo(L + pw, y(Math.log10(thr))); c.stroke(); c.setLineDash([]);
  c.fillStyle = "#9c9c9c"; c.fillText(thr.toFixed(1), 2, y(Math.log10(thr)) + 4);
  c.strokeStyle = "#338ced"; c.lineWidth = 1.6; c.beginPath(); ys.forEach((v, i) => (i ? c.lineTo(x(i), y(v)) : c.moveTo(x(i), y(v)))); c.stroke();
  pts.forEach((m, i) => { if (m.is_anomaly) { c.fillStyle = "#dc3c3d"; c.beginPath(); c.arc(x(i), y(ys[i]), 3, 0, 7); c.fill(); } });
}
function renderResults() {
  const d = S.man.device_eval || {}, o = S.man.offline_eval || {}, pc = (v) => (v == null ? "—" : (100 * v).toFixed(1) + " %");
  const cm = d.confusion_matrix || { labels: [], matrix: [] };
  const sev = Object.entries(d.severity_mae_by_size || {}).map(([k, v]) => `<tr><td>${k}</td><td>${v.true.toFixed(2)}</td><td>${v.mean_pred.toFixed(2)}</td><td>${v.mae.toFixed(3)}</td></tr>`).join("");
  const lat = d.latency_ms || {};
  $("results").innerHTML = `
  <h2>Measured on the ESP32 (hardware-in-the-loop, ${d.recordings} held-out recordings, ${d.windows} windows)</h2>
  <table><tr><th>Metric</th><th>ESP32</th></tr>
  <tr><td>Fault-type accuracy (normal / imbalance / misalignment)</td><td><b>${pc(d.class_accuracy)}</b></td></tr>
  <tr><td>Severity MAE on fault windows (fraction of largest fault)</td><td>${d.severity_mae_fault_windows?.toFixed(3)}</td></tr>
  <tr><td>Health tier exact / within one tier</td><td>${pc(d.tier_accuracy)} / <b>${pc(d.tier_within_one)}</b></td></tr>
  <tr><td>Unseen bearing faults flagged UNKNOWN / not called HEALTHY</td><td>${pc(d.unknown_fault_detection_rate)} / ${pc(d.unknown_fault_not_healthy_rate)}</td></tr>
  <tr><td>Known conditions wrongly flagged UNKNOWN</td><td>${pc(d.known_false_unknown_rate)}</td></tr>
  <tr><td>Shaft speed within 5 % of tachometer</td><td>${pc(d.rpm_within_5pct)}</td></tr>
  <tr><td>Latency per window (mean / p95)</td><td>${lat.total_ms?.mean.toFixed(2)} / ${lat.total_ms?.p95.toFixed(2)} ms (DSP ${lat.dsp_ms?.mean.toFixed(2)}, INT8 ${lat.inference_ms?.mean.toFixed(3)}, K-means ${lat.anomaly_ms?.mean.toFixed(3)})</td></tr>
  <tr><td>ESP32 vs laptop, same INT8 model</td><td>${pc(d.device_vs_laptop?.class_agreement)} identical decisions</td></tr></table>
  <table><tr><th>true \\ ESP32</th>${cm.labels.map((l) => `<th>${l}</th>`).join("")}</tr>${cm.matrix.map((r, i) => `<tr><th>${cm.labels[i]}</th>${r.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</table>
  <table><tr><th>condition</th><th>true severity</th><th>ESP32 mean</th><th>MAE</th></tr>${sev}</table>
  <h2>Offline (laptop)</h2>
  <table><tr><td>5-fold cross-validation by recording (retrained per fold)</td><td><b>${pc(o.cv?.accuracy_mean)} ± ${pc(o.cv?.accuracy_std)}</b></td></tr>
  <tr><td>Test split INT8 / float32</td><td>${pc(o.baselines?.tflite_int8)} / ${pc(o.baselines?.tflite_float32)}</td></tr>
  <tr><td>Baseline: logistic regression / vibration-level (RMS) threshold</td><td>${pc(o.baselines?.baseline_logreg_all_features)} / ${pc(o.baselines?.baseline_rms_threshold)}</td></tr>
  <tr><td>Unknown-fault ROC-AUC</td><td>${o.anomaly_auc?.toFixed(3)}</td></tr></table>
  <h2>How it works</h2>
<pre>ADXL345 3200 Hz (or recording streamed over USB) → window 2048 samples (0.64 s), new decision every 0.32 s
→ 31 features: per-axis log RMS / peak-to-peak / crest / kurtosis, Hann FFT, dominant frequency, centroid, entropy,
  harmonic ratios, irregularity, 9 band energies up to 1.6 kHz, shaft speed (harmonic-sum peak)
→ standardise → INT8 MLP 31-48-24-(3+1)  [${S.man.int8_bytes} bytes, TensorFlow Lite Micro]
     head[0..2] → softmax → fault type        head[3]/10 → severity 0..1
→ K-means (64 centroids): distance to everything trained → unknown fault if above threshold
→ level = severity (known fault) / score mapping (unknown, never HEALTHY) → EMA → health = 100(1-level)
→ tier with hysteresis: HEALTHY &lt;0.15≤ WATCH &lt;0.40≤ WARNING &lt;0.70≤ CRITICAL → OLED + LEDs + JSON</pre>
  <p class="note">Data: MaFaulDa (real machinery-fault simulator; imbalance 6–35 g, misalignment 0.5–2 mm; bearing faults never trained on).
  Every recording on this site was held out of training. The classifier is specific to that rig; on another machine the device uses LEARN.</p>`;
}

// ------------------------------------------------------------------ UI wiring
function setTab(t) {
  S.tab = t;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
  $("ctl-connect").hidden = t === "offline" || t === "results";
  $("ctl-demo").hidden = t !== "demo"; $("ctl-live").hidden = t !== "live"; $("ctl-offline").hidden = t !== "offline";
  $("controls").hidden = t === "results";
  $("dash").hidden = t === "results"; $("results").hidden = t !== "results";
  if (t === "results") renderResults();
  if (t !== "offline") offlineStop();
  S.preds = []; S.wave = []; S.scoreFrom = 0; S.current = null;
}
function wire() {
  document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
  $("btn-connect").onclick = connect; $("btn-disconnect").onclick = disconnect;
  $("btn-story").onclick = () => playList(storyList(), $("chk-realtime").checked);
  $("btn-play").onclick = () => playList([recById($("sel-rec").value)], $("chk-realtime").checked);
  $("btn-stop").onclick = () => { S.stop = true; };
  $("btn-all").onclick = () => playList(S.man.recordings, false);
  $("btn-reset").onclick = () => { S.scoreFrom = S.preds.length; };
  const cmd = (c, ev) => async () => { if (!S.connected) return alert("Connect the ESP32 first."); await send(c + "\n"); if (ev) addEvent(...ev); };
  $("btn-infer").onclick = async () => { await cmd("MODE INFER")(); await send("RAW ON\n"); addEvent("Live", "live inference from the ADXL345"); };
  $("btn-learn").onclick = cmd("LEARN", ["LEARN", "learning this machine's normal (~19 s) - keep it running normally"]);
  $("btn-forget").onclick = cmd("FORGET", ["FORGET", "baseline cleared"]);
  $("btn-selftest").onclick = cmd("SELFTEST", ["Self-test", "running golden vectors on the chip…"]);
  $("btn-devdemo").onclick = cmd("MODE DEMO", ["Board demo", "board plays its built-in story from flash (OLED/LEDs)"]);
  $("btn-info").onclick = async () => { const m = await request("INFO", (x) => x.type === "info", 2500, 2); if (m) addEvent("Info", `${m.chip} · ${m.backend} · arena ${m.tensor_arena_used} B · heap ${m.free_heap} B`); };
  $("btn-off-story").onclick = () => offlinePlay(storyList());
  $("btn-off-play").onclick = () => offlinePlay([recById($("sel-rec-off").value)]);
  $("btn-off-stop").onclick = offlineStop;
  if ("serial" in navigator) navigator.serial.addEventListener("disconnect", () => { addEvent("Serial", "USB unplugged"); disconnect(); });
}
(async () => {
  wire(); setTab("demo");
  try { await loadManifest(); } catch (e) { document.body.insertAdjacentHTML("afterbegin", `<p class="bad">Could not load data/manifest.json: ${e}</p>`); }
  if (!("serial" in navigator)) addEvent("Browser", "No Web Serial here (use Chrome/Edge on a laptop). The 'No board' tab still works.");
  const q = new URLSearchParams(location.search);
  if (q.get("play") === "offline") { setTab("offline"); offlinePlay(storyList()); }
  if (q.get("tab")) setTab(q.get("tab"));
  setInterval(render, 250);
})();
