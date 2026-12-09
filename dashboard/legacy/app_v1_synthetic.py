"""TinyML Motor Condition Monitoring - live dashboard.

    streamlit run dashboard/app.py

Input sources
  * Simulation      SIMULATED accelerometer signal -> laptop runs the deployed INT8 pipeline
  * Replay          recorded / generated CSV session streamed in real time -> laptop pipeline
  * ESP32 hardware  predictions computed ON THE ESP32 arrive over serial; the
                    laptop only displays them (it never recomputes and relabels them)

The simulation buttons change the generated SIGNAL. Every prediction, probability
and anomaly score shown is computed by the pipeline from that signal.
"""
from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import DATA_DIR, MODELS_DIR, load_config, read_json  # noqa: E402
from src.data.dataset import load_sessions  # noqa: E402
from src.data.synthetic import VibrationSimulator  # noqa: E402
from src.dsp.features import combined_spectrum  # noqa: E402
from src.serial_protocol.protocol import RawBatch  # noqa: E402
from src.serial_protocol.reader import SerialReader, list_ports  # noqa: E402

st.set_page_config(page_title="TinyML Motor Monitor", page_icon="⚙", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- palette
C = {
    "bg": "#141414", "surface": "#1b1b1b", "surface2": "#232323", "border": "#2e2e2e",
    "text": "#efefef", "text2": "#9c9c9c", "grid": "#2a2a2a",
    "x": "#338ced", "y": "#e76624", "z": "#00a888",  # categorical slots 1-3 (dark)
    "good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d", "neutral": "#8a8a8a",
}
SOURCES = ("Simulation", "Replay (CSV session)", "ESP32 hardware (serial)")
SIM_BUTTONS = [("OFF", "OFF"), ("NORMAL", "NORMAL"), ("IMBALANCE", "IMBALANCE"), ("LOOSE MOUNT", "LOOSE_MOUNT")]
ANOMALY_TYPES = {"Rub-like (HF friction bursts)": "ANOMALY_RUB",
                 "Bearing-like (non-sync tone)": "ANOMALY_BEARING"}
WAVE_SECONDS = 2.5
HISTORY = 90

CSS = f"""
<style>
  .block-container {{padding-top: 1.4rem; padding-bottom: 1rem; max-width: 1500px;}}
  h1, h2, h3, h4 {{letter-spacing: -0.01em;}}
  .hdr {{display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;
         border-bottom:1px solid {C['border']}; padding-bottom:10px; margin-bottom:12px;}}
  .hdr-title {{font-size:1.45rem; font-weight:650; color:{C['text']};}}
  .hdr-sub {{font-size:0.82rem; color:{C['text2']}; margin-top:2px;}}
  .badges {{display:flex; gap:6px; flex-wrap:wrap;}}
  .badge {{font-size:0.72rem; font-weight:600; padding:4px 9px; border-radius:6px; border:1px solid {C['border']};
           background:{C['surface2']}; color:{C['text']}; letter-spacing:0.02em; white-space:nowrap;}}
  .badge .k {{color:{C['text2']}; font-weight:500; margin-right:4px;}}
  .badge.sim {{border-color:{C['warning']}; color:{C['warning']};}}
  .badge.hw {{border-color:{C['good']}; color:{C['good']};}}
  .badge.warn {{border-color:{C['serious']}; color:{C['serious']};}}
  .card {{background:{C['surface']}; border:1px solid {C['border']}; border-radius:10px; padding:14px 16px;}}
  .cond {{border-left:6px solid var(--sc); min-height:178px;}}
  .cond-label {{font-size:0.75rem; color:{C['text2']}; text-transform:uppercase; letter-spacing:0.08em;}}
  .cond-state {{font-size:2.35rem; font-weight:750; color:var(--sc); line-height:1.15; margin:4px 0 6px 0;}}
  .cond-meta {{font-size:0.86rem; color:{C['text']};}}
  .cond-meta span {{color:{C['text2']};}}
  .kv {{display:grid; grid-template-columns: auto 1fr; gap:3px 12px; font-size:0.83rem;}}
  .kv .k {{color:{C['text2']};}}
  .kv .v {{color:{C['text']}; font-variant-numeric: tabular-nums;}}
  .sect {{font-size:0.78rem; color:{C['text2']}; text-transform:uppercase; letter-spacing:0.08em; margin:2px 0 4px 2px;}}
  .anom-num {{font-size:1.9rem; font-weight:700; font-variant-numeric: tabular-nums;}}
  .bar-outer {{height:10px; background:{C['surface2']}; border-radius:5px; position:relative; margin:8px 0 4px 0;}}
  .bar-inner {{height:10px; border-radius:5px;}}
  .bar-thr {{position:absolute; top:-4px; width:2px; height:18px; background:{C['text']};}}
  .note {{font-size:0.75rem; color:{C['text2']};}}
  div[data-testid="stMetricValue"] {{font-size:1.25rem;}}
  /* live view refreshes every 0.5 s: never dim "stale" elements (no flicker on video) */
  [data-stale="true"], .stale-element {{opacity:1 !important; transition:none !important;}}
  section[data-testid="stSidebar"] button p {{font-size:0.82rem; white-space:nowrap;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading model artifacts (TFLite) ...")
def load_artifacts():
    meta = read_json(MODELS_DIR / "metadata.json")
    pre = read_json(MODELS_DIR / "preprocessing.json")
    return meta, pre


def new_monitor(backend: str):
    from src.inference.pipeline import MotorMonitor

    return MotorMonitor(MODELS_DIR, backend=backend)


def state_style(state: str | None) -> tuple[str, str]:
    if state is None:
        return C["neutral"], "…"
    if state == "NORMAL":
        return C["good"], "✔"
    if state == "OFF":
        return C["neutral"], "■"
    if state in ("UNKNOWN_ANOMALY",):
        return C["critical"], "⚠"
    return C["warning"], "▲"


def pretty(state: str | None) -> str:
    return "—" if not state else state.replace("_", " ")


# ---------------------------------------------------------------- session state
def init_state() -> None:
    ss = st.session_state
    if "init" in ss:
        return
    cfg = load_config()
    ss.init = True
    ss.cfg = cfg
    ss.fs = float(cfg["signal"]["sample_rate_hz"])
    ss.lsb = float(cfg["sensor"]["lsb_g"])
    ss.source = SOURCES[0]
    ss.backend = "int8"
    ss.monitor = new_monitor("int8")
    ss.sim = VibrationSimulator(ss.fs, ss.lsb, cfg["sensor"]["max_counts"], seed=int(time.time()) % 100000,
                                condition="NORMAL")
    ss.sim_cond = "NORMAL"
    ss.severity = 1.0
    ss.anomaly_type = list(ANOMALY_TYPES)[0]
    ss.paused = False
    reset_streams()


def reset_streams() -> None:
    ss = st.session_state
    ss.wave = np.zeros((0, 3))
    ss.preds = deque(maxlen=HISTORY)
    ss.events = deque(maxlen=60)
    ss.t_last = time.monotonic()
    ss.debt = 0.0
    ss.last_final = None
    ss.last_anom = False
    ss.replay = ss.get("replay")
    ss.hw_info = ss.get("hw_info")
    ss.hw_status = None
    ss.hw_selftest = None
    ss.hw_raw_seen = False
    if "monitor" in ss:
        ss.monitor.reset()


def add_event(kind: str, detail: str) -> None:
    st.session_state.events.appendleft({"time": time.strftime("%H:%M:%S"), "event": kind, "detail": detail})


def record_prediction(p: dict, truth: str | None = None) -> None:
    ss = st.session_state
    rec = {k: p.get(k) for k in ("final_state", "raw_state", "predicted_class", "confidence", "probabilities",
                                 "anomaly_score", "anomaly_threshold", "is_anomaly", "dsp_ms", "inference_ms",
                                 "anomaly_ms", "total_ms", "source", "backend", "model_version", "sample_rate_hz",
                                 "dropped_samples", "sensor_status", "inference_location", "window_index")}
    rec["class_names"] = p.get("class_names") or (ss.hw_info or {}).get("class_names") or ss.monitor.class_names
    rec["truth"] = truth
    rec["wall"] = time.time()
    ss.preds.append(rec)
    if rec["final_state"] != ss.last_final:
        prev = ss.last_final
        ss.last_final = rec["final_state"]
        if prev is not None:
            kind = {"NORMAL": "Back to normal", "OFF": "Machine off",
                    "UNKNOWN_ANOMALY": "UNKNOWN ANOMALY"}.get(rec["final_state"], "Known fault detected")
            add_event(kind, f"{pretty(prev)} → {pretty(rec['final_state'])}  (conf {rec['confidence']:.0%}, "
                            f"anomaly {rec['anomaly_score']:.2f}/{rec['anomaly_threshold']:.2f})")
    if rec["is_anomaly"] and not ss.last_anom:
        add_event("Anomaly score > threshold", f"score {rec['anomaly_score']:.2f} > {rec['anomaly_threshold']:.2f} "
                                               f"(classifier: {pretty(rec['predicted_class'])})")
    ss.last_anom = bool(rec["is_anomaly"])


def append_wave(samples_g: np.ndarray) -> None:
    ss = st.session_state
    keep = int(WAVE_SECONDS * ss.fs)
    ss.wave = np.concatenate([ss.wave, samples_g])[-keep:]


# ---------------------------------------------------------------- data ingest
def ingest() -> None:
    ss = st.session_state
    now = time.monotonic()
    dt = now - ss.t_last
    ss.t_last = now
    if ss.source == SOURCES[2]:
        ingest_hardware()
        return
    if ss.paused:
        return
    ss.debt = min(ss.debt + dt * ss.fs, 2.0 * ss.fs)
    n = int(ss.debt)
    if n <= 0:
        return
    ss.debt -= n
    if ss.source == SOURCES[0]:
        x = ss.sim.generate(n)
        truth = ss.sim.condition
        src = "simulation"
    else:
        rp = ss.replay
        if not rp:
            return
        data = rp["data"]
        idx = (rp["pos"] + np.arange(n)) % len(data)
        x = data[idx]
        rp["pos"] = int((rp["pos"] + n) % len(data))
        truth = rp["label"]
        src = "replay"
    append_wave(x)
    for p in ss.monitor.push_samples(x, source=src):
        record_prediction(p, truth)


def ingest_hardware() -> None:
    ss = st.session_state
    r: SerialReader | None = ss.get("reader")
    if r is None:
        return
    raw = []
    for m in r.drain():
        if isinstance(m, RawBatch):
            raw.append(m.counts.astype(np.float64) * ss.lsb)
            ss.hw_raw_seen = True
        elif m.get("type") == "prediction":
            record_prediction(m, truth=None)
        elif m.get("type") == "status":
            ss.hw_status = m
        elif m.get("type") == "info":
            ss.hw_info = m
        elif m.get("type") == "selftest":
            ss.hw_selftest = m
            add_event("ESP32 self-test", f"{'PASS' if m.get('pass') else 'FAIL'} "
                                         f"{m.get('passed')}/{m.get('vectors')} vectors ({m.get('backend')})")
        elif m.get("type") == "error":
            add_event("ESP32 error", str(m.get("msg")))
    if raw:
        append_wave(np.concatenate(raw))


# ---------------------------------------------------------------- sidebar
def sidebar(meta: dict) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown("### ⚙ Input & control")
        src = st.radio("Input source", SOURCES, index=SOURCES.index(ss.source))
        if src != ss.source:
            ss.source = src
            reset_streams()
            add_event("Input source", src)

        if ss.source != SOURCES[2]:
            label = {"int8": "INT8 TFLite (deployed model)", "float32": "Float32 TFLite (reference)"}
            be = st.selectbox("Laptop inference model", ["int8", "float32"], format_func=label.get,
                              index=["int8", "float32"].index(ss.backend))
            if be != ss.backend:
                ss.backend = be
                ss.monitor = new_monitor(be)
                reset_streams()
                add_event("Model backend", label[be])
            ss.paused = st.toggle("Pause stream", value=ss.paused)

        if ss.source == SOURCES[0]:
            st.markdown("#### Simulated machine condition")
            st.caption("Buttons change the generated vibration signal only. The model must detect the change.")
            cols = st.columns(2)
            for i, (txt, cond) in enumerate(SIM_BUTTONS):
                kind = "primary" if ss.sim_cond == cond else "secondary"
                if cols[i % 2].button(txt, key=f"sim_{cond}", type=kind, width="stretch"):
                    set_sim(cond)
            ss.anomaly_type = st.selectbox("Reserved anomaly type (never trained on)", list(ANOMALY_TYPES),
                                           index=list(ANOMALY_TYPES).index(ss.anomaly_type))
            kind = "primary" if ss.sim_cond in ANOMALY_TYPES.values() else "secondary"
            if st.button("⚠ UNKNOWN ANOMALY", type=kind, width="stretch"):
                set_sim(ANOMALY_TYPES[ss.anomaly_type])
            ss.severity = st.slider("Fault severity (signal amplitude ×)", 0.5, 3.0, float(ss.severity), 0.25,
                                    help="1.0 = the distribution used for training/evaluation. Applies on the next "
                                         "condition switch. Scales only the injected fault components.")
            if st.button("New simulated fan / mounting", width="stretch"):
                ss.sim.new_machine()
                ss.sim.set_condition(ss.sim_cond, severity=ss.severity)
                add_event("Simulator", "new machine/mounting parameters drawn")

        elif ss.source == SOURCES[1]:
            st.markdown("#### Replay a recorded session")
            roots = {"Recorded (ESP32)": DATA_DIR / "recorded", "Synthetic": DATA_DIR / "synthetic" / "sessions"}
            avail = {k: v for k, v in roots.items() if v.exists() and any(v.rglob("*.csv"))}
            if not avail:
                st.info("No CSV sessions found. Run scripts/generate_dataset.py or record with collect_serial.py.")
            else:
                root_name = st.selectbox("Dataset", list(avail))
                files = sorted(avail[root_name].rglob("*.csv"))
                test_ids = set(meta["dataset"]["session_ids"].get("test", []) + meta["dataset"]["session_ids"].get("reserved", []))
                only_test = st.checkbox("Only held-out test / reserved sessions", value=True)
                if only_test:
                    files = [f for f in files if f.stem in test_ids] or files
                choice = st.selectbox("Session", files, format_func=lambda f: f"{f.parent.name} / {f.stem}")
                if st.button("▶ Load session", width="stretch", type="primary"):
                    s = load_sessions(choice)[0]
                    ss.replay = {"data": s.data, "label": s.label, "sid": s.session_id, "pos": 0,
                                 "file": str(choice.relative_to(ROOT))}
                    reset_streams()
                    add_event("Replay", f"{s.session_id} (ground truth {s.label})")
                if ss.replay:
                    st.caption(f"Playing **{ss.replay['sid']}** — ground-truth label **{ss.replay['label']}**")

        else:
            st.markdown("#### ESP32 serial link")
            ports = list_ports()
            names = [p[0] for p in ports]
            port = st.selectbox("Serial port", names or ["(none found)"],
                                format_func=lambda d: next((f"{d} — {desc}" for p, desc in ports if p == d), d))
            r = ss.get("reader")
            c1, c2 = st.columns(2)
            if c1.button("Connect", disabled=not names or r is not None, width="stretch", type="primary"):
                ss.reader = SerialReader(port, ss.cfg["serial"]["baud"])
                ss.reader.start()
                time.sleep(0.3)
                ss.reader.send("INFO")
                ss.reader.send("RAW ON")
                reset_streams()
                add_event("Serial", f"connecting to {port}")
            if c2.button("Disconnect", disabled=r is None, width="stretch"):
                r.send("RAW OFF")
                r.stop()
                ss.reader = None
                add_event("Serial", "disconnected")
            r = ss.get("reader")
            if r is not None:
                st.caption(f"{'🟢 connected' if r.connected else '🔴 not connected'} · lines {r.lines} · "
                           f"malformed {r.malformed} · reconnects {r.reconnects}" +
                           (f" · {r.last_error}" if r.last_error else ""))
                st.markdown("**Device commands**")
                b = st.columns(2)
                if b[0].button("Live inference", width="stretch"):
                    r.send("MODE INFER")
                if b[1].button("Embedded replay", width="stretch"):
                    r.send("MODE REPLAY")
                if b[0].button("Run self-test", width="stretch"):
                    r.send("SELFTEST")
                if b[1].button("Device info", width="stretch"):
                    r.send("INFO")
                raw_on = st.toggle("Stream raw samples (for plots)", value=True)
                if raw_on != ss.get("raw_on", True):
                    r.send("RAW ON" if raw_on else "RAW OFF")
                ss.raw_on = raw_on
            st.caption("Predictions in this mode are computed on the ESP32. The laptop only plots them.")

        st.divider()
        st.caption(f"Model `{meta.get('model_version')}` · trained on **{meta.get('trained_on_sources')}** data")


def set_sim(cond: str) -> None:
    ss = st.session_state
    ss.sim.set_condition(cond, severity=ss.severity)
    ss.sim_cond = cond
    add_event("Simulator input changed", f"signal → {pretty(cond)} (severity ×{ss.severity:g}) — ground truth, not a prediction")


# ---------------------------------------------------------------- charts
def base_layout(fig: go.Figure, title: str, height: int, ytitle: str, xtitle: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=C["text"]), x=0.01, y=0.97),
        height=height, margin=dict(l=56, r=14, t=40, b=40),
        paper_bgcolor=C["surface"], plot_bgcolor=C["surface"],
        font=dict(color=C["text2"], size=11),
        hoverlabel=dict(bgcolor=C["surface2"], font_color=C["text"], bordercolor=C["border"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(color=C["text"])),
    )
    fig.update_xaxes(title=xtitle, gridcolor=C["grid"], zeroline=False, linecolor=C["border"])
    fig.update_yaxes(title=ytitle, gridcolor=C["grid"], zeroline=False, linecolor=C["border"])
    return fig


def fig_wave(wave: np.ndarray, fs: float) -> go.Figure:
    fig = go.Figure()
    if len(wave):
        d = wave - wave.mean(axis=0, keepdims=True)
        d = d[-int(fs):]  # last 1.0 s: periodic structure stays visible
        t = (np.arange(len(d)) - len(d)) / fs
        for i, (ax, col) in enumerate(zip("XYZ", (C["x"], C["y"], C["z"]))):
            fig.add_trace(go.Scattergl(x=t, y=d[:, i], mode="lines", name=ax, line=dict(width=1.4, color=col),
                                       hovertemplate=f"{ax}: %{{y:.4f}} g<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    return base_layout(fig, "Live acceleration, last 1 s (per-axis mean / gravity removed)", 300, "acceleration (g)", "time (s)")


def fig_spectrum(wave: np.ndarray, p, dom_hz: float | None) -> go.Figure:
    fig = go.Figure()
    n = p.window_length
    if len(wave) >= n:
        f, a = combined_spectrum(wave[-n:], p)
        sel = f >= 1.0
        fig.add_trace(go.Scatter(x=f[sel], y=a[sel], mode="lines", name="|A| combined XYZ",
                                 line=dict(width=1.6, color=C["x"]), fill="tozeroy",
                                 fillcolor="rgba(51,140,237,0.12)",
                                 hovertemplate="%{x:.1f} Hz: %{y:.5f} g<extra></extra>", showlegend=False))
        for lo, hi in p.band_edges_hz[1:]:
            fig.add_vline(x=lo, line=dict(color=C["grid"], width=1, dash="dot"))
        k = int(np.argmax(np.where(f >= p.min_bin * p.bin_hz, a, 0)))
        fig.add_trace(go.Scatter(x=[f[k]], y=[a[k]], mode="markers+text", text=[f"  {f[k]:.1f} Hz"],
                                 textposition="middle right", textfont=dict(color=C["text"], size=11),
                                 marker=dict(size=9, color=C["text"], line=dict(width=2, color=C["surface"])),
                                 hovertemplate="dominant %{x:.1f} Hz<extra></extra>", showlegend=False))
        fig.update_yaxes(type="log", dtick=1, exponentformat="power")
    fig.update_xaxes(range=[0, p.sample_rate_hz / 2])
    return base_layout(fig, f"Frequency spectrum (Hann, {n}-pt FFT, {p.bin_hz:.2f} Hz/bin) — dotted lines = feature bands",
                       300, "amplitude (g, log)", "frequency (Hz)")


def fig_probs(last: dict | None, names: list[str]) -> go.Figure:
    fig = go.Figure()
    if last and last.get("probabilities"):
        pr = list(last["probabilities"])
        fig.add_trace(go.Bar(y=[pretty(n) for n in names], x=pr, orientation="h", marker=dict(color=C["x"]),
                             marker_line=dict(color=C["surface"], width=2),
                             text=[f"{v:.0%}" for v in pr], textposition="outside",
                             textfont=dict(color=C["text"]), cliponaxis=False,
                             hovertemplate="%{y}: %{x:.3f}<extra></extra>", showlegend=False))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    return base_layout(fig, "Classifier probabilities (known classes)", 230, "", "probability")


def fig_anomaly(preds: list[dict]) -> go.Figure:
    fig = go.Figure()
    if preds:
        y = [p["anomaly_score"] for p in preds]
        thr = preds[-1]["anomaly_threshold"]
        x = list(range(-len(y) + 1, 1))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="anomaly score",
                                 line=dict(width=2, color=C["x"]), marker=dict(size=5),
                                 hovertemplate="window %{x}: %{y:.2f}<extra></extra>", showlegend=False))
        over = [(xi, yi) for xi, yi in zip(x, y) if yi > thr]
        if over:
            fig.add_trace(go.Scatter(x=[o[0] for o in over], y=[o[1] for o in over], mode="markers",
                                     marker=dict(size=9, color=C["critical"], symbol="diamond",
                                                 line=dict(width=2, color=C["surface"])),
                                     hovertemplate="above threshold: %{y:.2f}<extra></extra>", showlegend=False))
        fig.add_hline(y=thr, line=dict(color=C["text2"], width=1.5, dash="dash"),
                      annotation_text=f"threshold {thr:.2f}", annotation_position="top left",
                      annotation_font=dict(color=C["text"], size=11))
        fig.update_yaxes(rangemode="tozero")
    return base_layout(fig, "K-means anomaly score history (one point per window)", 230, "distance", "window (0 = latest)")


# ---------------------------------------------------------------- main view
def header(meta: dict, last: dict | None) -> None:
    ss = st.session_state
    b = []
    if ss.source == SOURCES[0]:
        b += ['<span class="badge sim">SIMULATED INPUT</span>',
              '<span class="badge"><span class="k">INFERENCE</span>LAPTOP (same INT8 model as firmware)</span>'
              if ss.backend == "int8" else '<span class="badge"><span class="k">INFERENCE</span>LAPTOP · float32</span>']
    elif ss.source == SOURCES[1]:
        b += [f'<span class="badge sim">REPLAY · {ss.replay["sid"] if ss.replay else "no file"}</span>',
              '<span class="badge"><span class="k">INFERENCE</span>LAPTOP</span>']
    else:
        r = ss.get("reader")
        src = (last or {}).get("source", "")
        b += [f'<span class="badge hw">{"ESP32 EMBEDDED REPLAY" if src == "esp32-replay" else "ESP32 ADXL345 INPUT"}</span>',
              '<span class="badge hw"><span class="k">INFERENCE</span>ON ESP32</span>',
              f'<span class="badge {"hw" if r is not None and r.connected else "warn"}">'
              f'{"CONNECTED" if r is not None and r.connected else "DISCONNECTED"}</span>']
    mv = (last or {}).get("model_version") or meta.get("model_version")
    b.append(f'<span class="badge"><span class="k">MODEL</span>{mv}</span>')
    q = meta.get("tflite", {}).get("int8", {})
    b.append(f'<span class="badge"><span class="k">QUANT</span>INT8 · {q.get("size_bytes", "?")} B</span>')
    if meta.get("synthetic_only"):
        b.append('<span class="badge warn">MODEL TRAINED ON SYNTHETIC DATA</span>')
    st.markdown(
        f'<div class="hdr"><div><div class="hdr-title">TinyML Motor Condition Monitoring</div>'
        f'<div class="hdr-sub">ESP32-S3 · ADXL345 3-axis vibration · FFT features → INT8 neural network + '
        f'K-means anomaly detector</div></div><div class="badges">{"".join(b)}</div></div>',
        unsafe_allow_html=True)


def condition_card(last: dict | None) -> None:
    ss = st.session_state
    state = (last or {}).get("final_state")
    col, icon = state_style(state)
    if last is None:
        waiting = "Waiting for ESP32 predictions… (connect, then 'Live inference')" if ss.source == SOURCES[2] \
            else "Filling the first 1.28 s window…"
        body = f'<div class="cond-state" style="font-size:1.2rem">{waiting}</div>'
    else:
        truth = last.get("truth")
        truth_html = (f'<div class="cond-meta"><span>{"Simulator input" if ss.source == SOURCES[0] else "Ground truth"}'
                      f':</span> {pretty(truth)}</div>') if truth else ""
        body = (f'<div class="cond-state">{icon} {pretty(state)}</div>'
                f'<div class="cond-meta"><span>Classifier:</span> {pretty(last["predicted_class"])} '
                f'<span>· confidence</span> {last["confidence"]:.0%} <span>· raw window state:</span> '
                f'{pretty(last["raw_state"])}</div>{truth_html}')
    st.markdown(f'<div class="card cond" style="--sc:{col}"><div class="cond-label">Motor condition '
                f'(smoothed decision)</div>{body}</div>', unsafe_allow_html=True)


def anomaly_card(last: dict | None) -> None:
    if last is None:
        st.markdown('<div class="card" style="min-height:178px"><div class="cond-label">Anomaly detector</div>'
                    '<div class="note">no data yet</div></div>', unsafe_allow_html=True)
        return
    s, thr = float(last["anomaly_score"]), float(last["anomaly_threshold"])
    flag = bool(last["is_anomaly"])
    col = C["critical"] if flag else C["good"]
    scale = max(thr * 2.0, s * 1.05)
    st.markdown(
        f'<div class="card" style="min-height:178px"><div class="cond-label">Anomaly detector (independent of classifier)</div>'
        f'<div class="anom-num" style="color:{col}">{s:.2f}</div>'
        f'<div class="bar-outer"><div class="bar-inner" style="width:{min(100, 100 * s / scale):.1f}%;background:{col}"></div>'
        f'<div class="bar-thr" style="left:{100 * thr / scale:.1f}%"></div></div>'
        f'<div class="kv"><div class="k">threshold</div><div class="v">{thr:.2f} (99th pct of validation)</div>'
        f'<div class="k">flag</div><div class="v">{"⚠ ABOVE THRESHOLD" if flag else "✔ within known conditions"}</div></div></div>',
        unsafe_allow_html=True)


def runtime_card(last: dict | None, meta: dict, mon) -> None:
    ss = st.session_state
    hw = ss.source == SOURCES[2]

    def fmt(v, unit="ms", nd=2):
        return "n/a" if v is None else f"{v:.{nd}f} {unit}"

    rows = []
    if last:
        rows += [("DSP + features", fmt(last.get("dsp_ms"))), ("NN inference", fmt(last.get("inference_ms"), nd=3)),
                 ("Anomaly score", fmt(last.get("anomaly_ms"), nd=3)), ("Total / window", fmt(last.get("total_ms")))]
        fsr = last.get("sample_rate_hz")
        rows.append(("Sample rate", "n/a" if fsr is None else f"{fsr:.1f} Hz" + (" (measured)" if hw else " (nominal)")))
        if hw:
            rows.append(("Dropped samples", str(last.get("dropped_samples", "n/a"))))
            rows.append(("Sensor", str(last.get("sensor_status", "n/a"))))
    p = mon.dsp
    rows += [("Window / hop", f"{p.window_length} / {p.hop_length} samples ({p.window_length / p.sample_rate_hz:.2f} s)"),
             ("Model size", f"{meta.get('tflite', {}).get('int8', {}).get('size_bytes', '?')} B INT8 TFLite"),
             ("Runtime", (last or {}).get("backend") or (mon.runtime if not hw else "n/a"))]
    loc = "ESP32 (measured on device)" if hw else "laptop (host timing, NOT ESP32 timing)"
    kv = "".join(f'<div class="k">{k}</div><div class="v">{v}</div>' for k, v in rows)
    st.markdown(f'<div class="card"><div class="cond-label">Runtime metrics · {loc}</div><div class="kv" '
                f'style="margin-top:6px">{kv}</div></div>', unsafe_allow_html=True)


@st.fragment(run_every=0.5)
def live_view() -> None:
    ss = st.session_state
    meta, _ = load_artifacts()
    ingest()
    preds = list(ss.preds)
    last = preds[-1] if preds else None
    header(meta, last)
    names = (last or {}).get("class_names") or ss.monitor.class_names

    c1, c2, c3 = st.columns([1.35, 1.0, 1.0])
    with c1:
        condition_card(last)
    with c2:
        st.plotly_chart(fig_probs(last, names), key="probs", config={"displayModeBar": False})
    with c3:
        anomaly_card(last)

    c4, c5 = st.columns([1.0, 1.0])
    with c4:
        st.plotly_chart(fig_wave(ss.wave, ss.fs), key="wave", config={"displayModeBar": False})
    with c5:
        if ss.source == SOURCES[2] and not ss.hw_raw_seen:
            st.markdown('<div class="card" style="height:300px"><div class="cond-label">Frequency spectrum</div>'
                        '<div class="note">n/a — enable "Stream raw samples" so the ESP32 sends its raw window.'
                        '</div></div>', unsafe_allow_html=True)
        else:
            st.plotly_chart(fig_spectrum(ss.wave, ss.monitor.dsp, None), key="spec", config={"displayModeBar": False})
        if ss.source == SOURCES[2]:
            st.caption("Spectrum drawn on the laptop from the ESP32 raw stream (display only).")

    c6, c7, c8 = st.columns([1.15, 0.85, 1.0])
    with c6:
        st.plotly_chart(fig_anomaly(preds[-60:]), key="anom", config={"displayModeBar": False})
    with c7:
        runtime_card(last, meta, ss.monitor)
    with c8:
        st.markdown('<div class="sect">Event history</div>', unsafe_allow_html=True)
        ev = list(ss.events)[:12]
        if ev:
            st.dataframe(pd.DataFrame(ev), hide_index=True, height=200,
                         column_config={"time": st.column_config.TextColumn(width="small"),
                                        "event": st.column_config.TextColumn(width="medium")})
        else:
            st.markdown('<div class="note">No events yet.</div>', unsafe_allow_html=True)

    if ss.source == SOURCES[2] and ss.hw_info:
        i = ss.hw_info
        st.caption(f"ESP32: {i.get('chip')} rev {i.get('chip_revision')} · flash {i.get('flash_bytes', 0) // 1048576} MB · "
                   f"PSRAM {'yes' if i.get('psram_found') else 'no'} · fw {i.get('firmware_version')} · backend "
                   f"{i.get('backend')} · arena {i.get('tensor_arena_used')} B · sensor {i.get('sensor_status')} "
                   f"({i.get('sensor_device_id')}) · OLED {'yes' if i.get('oled') else 'no'}")
    else:
        st.caption("Pipeline per window: 1024 samples × 3 axes → mean removal → time-domain stats + Hann FFT → "
                   f"{ss.monitor.dsp.num_features} features → standardise → INT8 MLP + K-means distance → "
                   "2-of-3 majority smoothing. The ESP32 firmware runs the same steps (verified by golden-vector parity tests).")


def main() -> None:
    init_state()
    meta, _ = load_artifacts()
    sidebar(meta)
    live_view()


main()
