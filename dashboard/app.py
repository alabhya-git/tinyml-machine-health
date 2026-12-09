"""TinyML Machine Health Monitor - demo console (v2).

    streamlit run dashboard/app.py

Input sources
  * ESP32 - machine recordings (hardware-in-the-loop)
        Held-out recordings of a real machinery-fault rig (MaFaulDa) are streamed
        over USB into the ESP32. The ESP32 computes EVERYTHING (FFT features, INT8
        multi-task network, K-means unknown-fault score, health tier). The laptop
        shows the device's answer next to the recording's ground truth.
  * ESP32 - live sensor
        The ADXL345 on the board; predictions computed on the ESP32. LEARN teaches
        the device the normal vibration of whatever it is attached to.
  * Laptop - replay recordings (no board)
        Same recordings, same INT8 model, run on the laptop (for practice / no hardware).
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

from src.config import MODELS_DIR, DspParams, load_config, read_json  # noqa: E402
from src.dsp.features import combined_spectrum  # noqa: E402
from src.inference.health import TIERS, HealthParams, tier_of_level, true_level  # noqa: E402
from src.serial_protocol.hil import FULL_SCALE, HilPlayer, catalogue, demo_playlist  # noqa: E402
from src.serial_protocol.reader import list_ports  # noqa: E402
from src.serial_protocol.stream_client import StreamClient  # noqa: E402

st.set_page_config(page_title="TinyML Machine Health", page_icon="⚙", layout="wide", initial_sidebar_state="expanded")

C = {
    "bg": "#141414", "surface": "#1b1b1b", "surface2": "#232323", "border": "#2e2e2e",
    "text": "#efefef", "text2": "#9c9c9c", "grid": "#2a2a2a",
    "x": "#338ced", "y": "#e76624", "z": "#00a888",
    "good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d", "neutral": "#8a8a8a",
}
TIER_COL = {"HEALTHY": C["good"], "WATCH": C["warning"], "WARNING": C["serious"], "CRITICAL": C["critical"]}
TIER_FILL = {"HEALTHY": "rgba(10,172,35,0.10)", "WATCH": "rgba(251,179,21,0.10)",
             "WARNING": "rgba(241,138,89,0.12)", "CRITICAL": "rgba(220,60,61,0.13)"}
SOURCES = ("ESP32 · machine recordings (hardware-in-the-loop)", "ESP32 · live sensor", "Laptop · replay recordings (no board)")
HISTORY = 120

CSS = f"""
<style>
  .block-container {{padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1560px;}}
  .hdr {{display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;
         border-bottom:1px solid {C['border']}; padding-bottom:10px; margin-bottom:12px;}}
  .hdr-title {{font-size:1.45rem; font-weight:650; color:{C['text']};}}
  .hdr-sub {{font-size:0.82rem; color:{C['text2']}; margin-top:2px;}}
  .badges {{display:flex; gap:6px; flex-wrap:wrap;}}
  .badge {{font-size:0.72rem; font-weight:600; padding:4px 9px; border-radius:6px; border:1px solid {C['border']};
           background:{C['surface2']}; color:{C['text']}; letter-spacing:0.02em; white-space:nowrap;}}
  .badge .k {{color:{C['text2']}; font-weight:500; margin-right:4px;}}
  .badge.hw {{border-color:{C['good']}; color:{C['good']};}}
  .badge.lap {{border-color:{C['warning']}; color:{C['warning']};}}
  .badge.warn {{border-color:{C['serious']}; color:{C['serious']};}}
  .card {{background:{C['surface']}; border:1px solid {C['border']}; border-radius:10px; padding:14px 16px; min-height:212px;}}
  .tier {{border-left:7px solid var(--tc);}}
  .lbl {{font-size:0.74rem; color:{C['text2']}; text-transform:uppercase; letter-spacing:0.08em;}}
  .tier-name {{font-size:2.5rem; font-weight:800; color:var(--tc); line-height:1.05; margin-top:4px;}}
  .health {{font-size:1.05rem; color:{C['text']}; margin:2px 0 6px 0;}}
  .health b {{font-size:1.6rem; color:var(--tc);}}
  .bar-outer {{height:10px; background:{C['surface2']}; border-radius:5px; margin:4px 0 10px 0;}}
  .bar-inner {{height:10px; border-radius:5px; background:var(--tc);}}
  .cond {{font-size:1.25rem; font-weight:700; color:{C['text']};}}
  .kv {{display:grid; grid-template-columns: auto 1fr; gap:3px 12px; font-size:0.84rem; margin-top:6px;}}
  .kv .k {{color:{C['text2']};}}
  .kv .v {{color:{C['text']}; font-variant-numeric: tabular-nums;}}
  .ok {{color:{C['good']}; font-weight:700;}} .bad {{color:{C['critical']}; font-weight:700;}}
  .big {{font-size:1.9rem; font-weight:750; font-variant-numeric: tabular-nums; color:{C['text']};}}
  .note {{font-size:0.75rem; color:{C['text2']};}}
  .sect {{font-size:0.78rem; color:{C['text2']}; text-transform:uppercase; letter-spacing:0.08em; margin:2px 0 4px 2px;}}
  [data-stale="true"], .stale-element {{opacity:1 !important; transition:none !important;}}
  section[data-testid="stSidebar"] button p {{font-size:0.82rem; white-space:nowrap;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading model + held-out recordings ...")
def load_all():
    from src.data.processed import load_for_model

    cfg = load_config()
    meta = read_json(MODELS_DIR / "metadata.json")
    pre = read_json(MODELS_DIR / "preprocessing.json")
    p = DspParams.from_dict(pre["dsp"])
    sessions = load_for_model(cfg, meta, p)
    cat = catalogue(sessions, meta, p.lsb_g)
    return cfg, meta, p, cat


def pretty(s: str | None) -> str:
    return "—" if not s else s.replace("_", " ")


def severity_text(label: str, sev: float) -> str:
    if label in FULL_SCALE:
        full, unit = FULL_SCALE[label]
        return f"{sev:.0%}  (≈ {sev * full:.1f} {unit})"
    return f"{sev:.0%}"


def truth_tier(rec, hp: HealthParams) -> str | None:
    if rec is None or rec.label.startswith("ANOMALY"):
        return None
    return TIERS[tier_of_level(true_level(rec.label, rec.severity), hp)]


# ---------------------------------------------------------------- state
def init_state() -> None:
    ss = st.session_state
    if "init" in ss:
        return
    ss.init = True
    ss.source = SOURCES[0]
    ss.client = None
    ss.player = None
    ss.info = None
    ss.events = deque(maxlen=60)
    ss.live = deque(maxlen=HISTORY)
    ss.status = None
    ss.realtime = True
    ss.lap = None          # laptop replay state
    ss.score_from = 0      # scoreboard reset index


def add_event(kind: str, detail: str) -> None:
    st.session_state.events.appendleft({"time": time.strftime("%H:%M:%S"), "event": kind, "detail": detail})


def connect(port: str, fs: float, lsb: float) -> None:
    ss = st.session_state
    try:
        ss.client = StreamClient(port)
        ss.info = ss.client.info()
        ss.player = HilPlayer(ss.client, fs, lsb)
        add_event("Connected", f"{port} · fw {(ss.info or {}).get('firmware_version')} · model {(ss.info or {}).get('model_version')}")
    except Exception as e:  # noqa: BLE001
        ss.client = None
        add_event("Connect failed", str(e))


def disconnect() -> None:
    ss = st.session_state
    if ss.player:
        ss.player.stop()
    if ss.client:
        ss.client.close()
    ss.client = ss.player = ss.info = None
    add_event("Disconnected", "")


# ---------------------------------------------------------------- sidebar
def recording_picker(cat, key: str):
    groups = {}
    for r in cat:
        g = ("Normal" if r.label == "NORMAL" else "Unseen bearing fault (never trained on)" if r.label.startswith("ANOMALY")
             else f"{r.label.title()} {r.severity_label}")
        groups.setdefault(g, []).append(r)
    order = sorted(groups, key=lambda g: (g.startswith("Unseen"), g != "Normal", g.split(" ")[0],
                                          float("".join(ch for ch in g.split(" ")[-1] if ch.isdigit() or ch == ".") or 0)))
    g = st.selectbox("Condition", order, key=f"{key}_g")
    recs = sorted(groups[g], key=lambda r: r.rot_hz)
    return st.selectbox("Recording (held-out)", recs, format_func=lambda r: r.title, key=f"{key}_r")


def sidebar(cfg, meta, p, cat) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown("### ⚙ Demo console")
        src = st.radio("Input", SOURCES, index=SOURCES.index(ss.source))
        if src != ss.source:
            if ss.player:
                ss.player.stop()
            ss.source = src
            ss.live.clear()
            add_event("Input", src)

        if ss.source in SOURCES[:2]:
            st.markdown("#### ESP32 link")
            ports = list_ports()
            names = [pp[0] for pp in ports]
            port = st.selectbox("Serial port", names or ["(none)"],
                                format_func=lambda d: next((f"{d} — {desc}" for pp, desc in ports if pp == d), d))
            c1, c2 = st.columns(2)
            if c1.button("Connect", disabled=not names or ss.client is not None, type="primary", width="stretch"):
                connect(port, p.sample_rate_hz, p.lsb_g)
            if c2.button("Disconnect", disabled=ss.client is None, width="stretch"):
                disconnect()
            if ss.info:
                i = ss.info
                mismatch = i.get("model_version") != meta.get("model_version")
                st.caption(f"{'⚠ model differs from laptop artifacts · ' if mismatch else ''}fw {i.get('firmware_version')} · "
                           f"{i.get('backend')} · {i.get('sample_rate_hz'):.0f} Hz · sensor {i.get('sensor_status')}")

        if ss.source == SOURCES[0]:
            st.markdown("#### Play recordings into the ESP32")
            ss.realtime = st.toggle("Real-time pace (watch the OLED)", value=ss.realtime)
            dis = ss.player is None
            if st.button("▶ Play the demo story", type="primary", width="stretch", disabled=dis):
                pl = demo_playlist(cat)
                ss.player.play(pl, realtime=ss.realtime)
                add_event("Demo story", " → ".join(r.title.split(" @")[0] for r in pl))
            rec = recording_picker(cat, "hil")
            c1, c2 = st.columns(2)
            if c1.button("▶ Play", width="stretch", disabled=dis):
                ss.player.play([rec], realtime=ss.realtime)
                add_event("Play", rec.title)
            if c2.button("■ Stop", width="stretch", disabled=dis):
                ss.player.stop()
            if st.button("Play ALL held-out (scoreboard)", width="stretch", disabled=dis):
                ss.player.play(list(cat), realtime=False)
                add_event("Batch", f"{len(cat)} recordings, fast")
            if st.button("Reset scoreboard", width="stretch", disabled=dis):
                ss.score_from = len(ss.player.preds)

        elif ss.source == SOURCES[1]:
            st.markdown("#### Device")
            dis = ss.client is None
            b = st.columns(2)
            if b[0].button("Live inference", width="stretch", disabled=dis):
                ss.client.command("MODE INFER")
                ss.client.command("RAW ON")
            if b[1].button("Self-test", width="stretch", disabled=dis):
                ss.client.command("SELFTEST")
            if b[0].button("🧠 LEARN normal", width="stretch", disabled=dis, type="primary"):
                ss.client.command("LEARN")
                add_event("LEARN", "device is learning this machine's normal (~19 s) - keep it running normally")
            if b[1].button("Forget baseline", width="stretch", disabled=dis):
                ss.client.command("FORGET")
                add_event("FORGET", "learned baseline cleared")
            st.caption("LEARN: the ESP32 learns the normal vibration of whatever it is attached to "
                       "(on-device statistics, stored in flash). Afterwards any change raises the tier.")

        else:
            st.markdown("#### Laptop replay")
            rec = recording_picker(cat, "lap")
            if st.button("▶ Load & play", type="primary", width="stretch"):
                from src.inference.pipeline import MotorMonitor

                mon = MotorMonitor(MODELS_DIR, backend="int8")
                ss.lap = {"rec": rec, "pos": 0, "mon": mon, "t": time.monotonic(), "debt": 0.0}
                ss.live.clear()
                add_event("Laptop replay", rec.title)
        st.divider()
        st.caption(f"Model `{meta.get('model_version')}` · trained on **{meta.get('trained_on_sources')}** "
                   f"(real machinery-fault rig, SMT/UFRJ). Recordings offered here were held out of training.")


# ---------------------------------------------------------------- data
def collect(p) -> tuple[list[tuple[dict, object]], np.ndarray]:
    """[(prediction, truth recording or None)] + the latest signal (g) for plotting."""
    ss = st.session_state
    wave = np.zeros((0, 3))
    if ss.source == SOURCES[0]:
        if ss.player is None:
            return [], wave
        if ss.player.error:
            add_event("Stream error", ss.player.error)
            ss.player.error = None
        chunks = list(ss.player.wave)
        if chunks:
            wave = np.concatenate(chunks)
        return ss.player.snapshot()[-HISTORY:], wave
    if ss.source == SOURCES[1]:
        cli = ss.client
        if cli is not None:
            while not cli.q.empty():
                m = cli.q.get()
                t = m.get("type")
                if t == "prediction" and m.get("source") == "esp32-adxl345":
                    ss.live.append((m, None))
                elif t == "status":
                    ss.status = m
                elif t == "learn":
                    add_event("Baseline", f"{m.get('state')}" + (f" · threshold {m['threshold']:.2f}" if "threshold" in m else ""))
                elif t == "selftest":
                    add_event("Self-test", f"{'PASS' if m.get('pass') else 'FAIL'} {m.get('passed')}/{m.get('vectors')}")
                elif t == "info":
                    ss.info = m
            raws = list(cli.raw)
            if raws:
                wave = np.concatenate(raws)[-int(p.sample_rate_hz * 1.0):] * p.lsb_g
        return list(ss.live), wave
    lap = ss.lap
    if lap:
        now = time.monotonic()
        lap["debt"] = min(lap["debt"] + (now - lap["t"]) * p.sample_rate_hz, 2 * p.sample_rate_hz)
        lap["t"] = now
        n = int(lap["debt"])
        lap["debt"] -= n
        data = lap["rec"].counts.astype(np.float64) * p.lsb_g
        idx = (lap["pos"] + np.arange(n)) % len(data)
        lap["pos"] = int((lap["pos"] + n) % len(data))
        for pr in lap["mon"].push_samples(data[idx], source="laptop-replay"):
            pr.update({"tier": pr["tier"], "health": pr["health"], "inference_location": "laptop"})
            ss.live.append((pr, lap["rec"]))
        wave = data[(lap["pos"] - np.arange(p.window_length)[::-1]) % len(data)]
    return list(ss.live), wave


# ---------------------------------------------------------------- charts
def base_layout(fig, title, height, ytitle, xtitle):
    fig.update_layout(title=dict(text=title, font=dict(size=13, color=C["text"]), x=0.01, y=0.97),
                      height=height, margin=dict(l=56, r=14, t=40, b=40), paper_bgcolor=C["surface"],
                      plot_bgcolor=C["surface"], font=dict(color=C["text2"], size=11),
                      hoverlabel=dict(bgcolor=C["surface2"], font_color=C["text"], bordercolor=C["border"]),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(color=C["text"])))
    fig.update_xaxes(title=xtitle, gridcolor=C["grid"], zeroline=False, linecolor=C["border"])
    fig.update_yaxes(title=ytitle, gridcolor=C["grid"], zeroline=False, linecolor=C["border"])
    return fig


def fig_health(items, hp: HealthParams):
    fig = go.Figure()
    edges = [0.0, hp.watch, hp.warning, hp.critical, 1.0]
    for i, t in enumerate(TIERS):  # health = 100 (1 - level): bands top-down
        fig.add_hrect(y0=100 * (1 - edges[i + 1]), y1=100 * (1 - edges[i]), fillcolor=TIER_FILL[t], line_width=0,
                      annotation_text=t, annotation_position="right", annotation_font=dict(size=9, color=TIER_COL[t]))
    if items:
        x = list(range(-len(items) + 1, 1))
        h = [m.get("health", 100) for m, _ in items]
        cols = [TIER_COL.get(m.get("tier"), C["neutral"]) for m, _ in items]
        fig.add_trace(go.Scatter(x=x, y=h, mode="lines+markers", name="device health", line=dict(width=2, color=C["text"]),
                                 marker=dict(size=6, color=cols), hovertemplate="health %{y}<extra></extra>"))
        tr = [(xi, 100 * (1 - true_level(r.label, r.severity))) for xi, (m, r) in zip(x, items)
              if r is not None and not r.label.startswith("ANOMALY")]
        if tr:
            fig.add_trace(go.Scatter(x=[a for a, _ in tr], y=[b for _, b in tr], mode="lines", name="ground truth (fault size)",
                                     line=dict(width=1.5, color=C["x"], dash="dash"), hovertemplate="true %{y:.0f}<extra></extra>"))
    fig.update_yaxes(range=[-2, 102])
    return base_layout(fig, "Health over time (one point per 0.32 s window)", 300, "health (0-100)", "window (0 = latest)")


def fig_spectrum(wave, p, rot_hz):
    fig = go.Figure()
    n = p.window_length
    if len(wave) >= n // 2:
        w = wave[-n:] if len(wave) >= n else np.vstack([np.zeros((n - len(wave), 3)), wave])
        f, a = combined_spectrum(w, p)
        sel = (f >= 2) & (f <= 800)
        fig.add_trace(go.Scatter(x=f[sel], y=a[sel], mode="lines", line=dict(width=1.5, color=C["x"]), fill="tozeroy",
                                 fillcolor="rgba(51,140,237,0.12)", hovertemplate="%{x:.1f} Hz: %{y:.4f} g<extra></extra>",
                                 showlegend=False))
        if rot_hz and rot_hz > 0:
            for k, col in ((1, C["warning"]), (2, C["serious"]), (3, C["neutral"])):
                fig.add_vline(x=k * rot_hz, line=dict(color=col, width=1.2, dash="dot"),
                              annotation_text=f"{k}×", annotation_font=dict(color=col, size=10))
        fig.update_yaxes(type="log", exponentformat="power")
    fig.update_xaxes(range=[0, 800])
    return base_layout(fig, "Spectrum of the current signal · dotted = 1×/2×/3× shaft speed estimated BY THE DEVICE",
                       300, "amplitude (g, log)", "frequency (Hz)")


def fig_probs(last, names):
    fig = go.Figure()
    if last and last.get("probabilities"):
        pr = list(last["probabilities"])
        fig.add_trace(go.Bar(y=[pretty(n) for n in names], x=pr, orientation="h", marker=dict(color=C["x"]),
                             text=[f"{v:.0%}" for v in pr], textposition="outside", textfont=dict(color=C["text"]),
                             cliponaxis=False, showlegend=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    return base_layout(fig, "Fault-type probabilities (multi-task INT8 net)", 230, "", "probability")


def fig_anomaly(items):
    fig = go.Figure()
    if items:
        y = [m["anomaly_score"] for m, _ in items]
        thr = items[-1][0]["anomaly_threshold"]
        x = list(range(-len(y) + 1, 1))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(width=2, color=C["x"]), marker=dict(size=4),
                                 showlegend=False, hovertemplate="%{y:.2f}<extra></extra>"))
        fig.add_hline(y=thr, line=dict(color=C["text2"], dash="dash"), annotation_text=f"unknown-fault threshold {thr:.2f}",
                      annotation_font=dict(color=C["text"], size=10))
        fig.update_yaxes(type="log")
    return base_layout(fig, "Unknown-fault score (K-means distance to everything trained)", 230, "distance (log)", "window")


# ---------------------------------------------------------------- cards
def header(meta, items) -> None:
    ss = st.session_state
    b = []
    if ss.source == SOURCES[0]:
        b += ['<span class="badge hw">INPUT: REAL RIG RECORDINGS → USB → ESP32</span>',
              '<span class="badge hw"><span class="k">INFERENCE</span>ON ESP32</span>']
    elif ss.source == SOURCES[1]:
        b += ['<span class="badge hw">INPUT: ADXL345 ON THE BOARD</span>', '<span class="badge hw"><span class="k">INFERENCE</span>ON ESP32</span>']
    else:
        b += ['<span class="badge lap">INPUT: REAL RIG RECORDINGS</span>', '<span class="badge lap"><span class="k">INFERENCE</span>LAPTOP (same INT8 model)</span>']
    conn = ss.client is not None
    if ss.source != SOURCES[2]:
        b.append(f'<span class="badge {"hw" if conn else "warn"}">{"CONNECTED" if conn else "NOT CONNECTED"}</span>')
    q = meta.get("tflite", {}).get("int8", {})
    b.append(f'<span class="badge"><span class="k">MODEL</span>{meta.get("model_version")} · INT8 {q.get("size_bytes", "?")} B</span>')
    st.markdown(f'<div class="hdr"><div><div class="hdr-title">TinyML Machine Health Monitor</div><div class="hdr-sub">'
                f'ESP32-S3 · 3200 Hz vibration · FFT features → INT8 multi-task net (fault type + severity) + K-means '
                f'unknown-fault detector → health tier</div></div><div class="badges">{"".join(b)}</div></div>',
                unsafe_allow_html=True)


def health_card(last) -> None:
    if not last:
        st.markdown('<div class="card"><div class="lbl">Machine health</div><div class="note" style="margin-top:12px">'
                    'Waiting for predictions…</div></div>', unsafe_allow_html=True)
        return
    tier, health = last.get("tier", "HEALTHY"), int(last.get("health", 100))
    col = TIER_COL.get(tier, C["neutral"])
    cond = last.get("condition") or last.get("final_state")
    label = last.get("predicted_class")
    is_fault = cond in FULL_SCALE
    sev = severity_text(cond, last.get("severity", 0.0)) if is_fault else "—"
    rot = last.get("rot_hz", 0.0)
    who = "ESP32" if last.get("inference_location") == "esp32" else "laptop"
    st.markdown(
        f'<div class="card tier" style="--tc:{col}"><div class="lbl">Machine health · decided on the {who}</div>'
        f'<div class="tier-name">{tier}</div><div class="health"><b>{health}</b> / 100</div>'
        f'<div class="bar-outer"><div class="bar-inner" style="width:{health}%"></div></div>'
        f'<div class="cond">{pretty(cond)}</div><div class="kv">'
        f'<div class="k">severity</div><div class="v">{sev}</div>'
        f'<div class="k">confidence</div><div class="v">{last.get("confidence", 0):.0%} ({pretty(label)})</div>'
        f'<div class="k">shaft speed</div><div class="v">{rot:.1f} Hz · {rot * 60:.0f} rpm</div>'
        f'<div class="k">why</div><div class="v">{pretty(last.get("top_feature"))} {last.get("top_sigma", 0):+.1f}σ</div>'
        f'</div></div>', unsafe_allow_html=True)


def truth_card(last, rec, hp) -> None:
    ss = st.session_state
    if ss.source == SOURCES[1]:
        base = (last or {}).get("baseline", "NONE")
        prog = (last or {}).get("learn_progress", 0)
        ratio = (last or {}).get("baseline_ratio", 0.0)
        st.markdown(
            f'<div class="card"><div class="lbl">On-device learned baseline</div><div class="big">{base}</div>'
            f'<div class="kv"><div class="k">learning</div><div class="v">{prog}%</div>'
            f'<div class="k">deviation / threshold</div><div class="v">{ratio:.2f} {"(changed!)" if ratio > 1 else ""}</div>'
            f'<div class="k">vibration</div><div class="v">{"none (still)" if (last or {}).get("still") else "present"}</div></div>'
            f'<div class="note" style="margin-top:8px">LEARN fits mean/σ of the 31 features on the chip (40 windows) and '
            f'calibrates its own threshold (20 windows). Stored in flash; survives reboot.</div></div>', unsafe_allow_html=True)
        return
    if rec is None:
        st.markdown('<div class="card"><div class="lbl">Ground truth</div><div class="note" style="margin-top:12px">'
                    'Play a recording.</div></div>', unsafe_allow_html=True)
        return
    tt = truth_tier(rec, hp)
    unseen = rec.label.startswith("ANOMALY")
    ok_cls = (last.get("is_anomaly") if unseen else last.get("predicted_class") == rec.label) if last else False
    ok_tier = (last.get("tier") != "HEALTHY") if unseen else (last.get("tier") == tt) if last else False
    sev = "—" if rec.label == "NORMAL" or unseen else f"{rec.severity_label} ({rec.severity:.0%})"
    st.markdown(
        f'<div class="card"><div class="lbl">Ground truth of this recording · {rec.split}</div>'
        f'<div class="big">{pretty(rec.label if not unseen else "UNSEEN " + rec.fault)}</div><div class="kv">'
        f'<div class="k">fault size</div><div class="v">{sev}</div>'
        f'<div class="k">true tier</div><div class="v">{tt or "not HEALTHY (unknown fault)"}</div>'
        f'<div class="k">tachometer</div><div class="v">{rec.rot_hz:.1f} Hz · {rec.rot_hz * 60:.0f} rpm</div>'
        f'<div class="k">device: type</div><div class="v"><span class="{"ok" if ok_cls else "bad"}">{"✔" if ok_cls else "✘"}</span> '
        f'{"flagged UNKNOWN" if unseen and ok_cls else ""}</div>'
        f'<div class="k">device: tier</div><div class="v"><span class="{"ok" if ok_tier else "bad"}">{"✔" if ok_tier else "✘"}</span></div>'
        f'</div><div class="note" style="margin-top:6px">{rec.session_id}</div></div>', unsafe_allow_html=True)


def scoreboard(items, hp) -> None:
    ss = st.session_state
    if ss.source == SOURCES[1]:
        s = ss.status or {}
        st.markdown(f'<div class="card"><div class="lbl">Sensor</div><div class="kv">'
                    f'<div class="k">status</div><div class="v">{s.get("sensor_status", "—")}</div>'
                    f'<div class="k">sample rate</div><div class="v">{s.get("sample_rate_hz", 0):.1f} Hz (measured)</div>'
                    f'<div class="k">dropped</div><div class="v">{s.get("dropped_samples", "—")}</div>'
                    f'<div class="k">free heap</div><div class="v">{s.get("free_heap", "—")} B</div></div></div>',
                    unsafe_allow_html=True)
        return
    rows = [(m, r) for m, r in items[ss.score_from if ss.source == SOURCES[0] else 0:] if r is not None]
    known = [(m, r) for m, r in rows if not r.label.startswith("ANOMALY")]
    unk = [(m, r) for m, r in rows if r.label.startswith("ANOMALY")]
    acc = np.mean([m["predicted_class"] == r.label for m, r in known]) if known else None
    tacc = np.mean([m["tier"] == truth_tier(r, hp) for m, r in known]) if known else None
    flt = [(m, r) for m, r in known if r.label != "NORMAL"]
    mae = np.mean([abs(m["severity"] - r.severity) for m, r in flt]) if flt else None
    det = np.mean([bool(m["is_anomaly"]) for m, _ in unk]) if unk else None
    f = lambda v, pct=True: "—" if v is None else (f"{v:.1%}" if pct else f"{v:.3f}")  # noqa: E731
    lat = [m.get("total_ms", 0) for m, _ in items[-30:]]
    st.markdown(f'<div class="card"><div class="lbl">Live scoreboard · {len(rows)} windows</div><div class="kv">'
                f'<div class="k">fault-type accuracy</div><div class="v">{f(acc)}</div>'
                f'<div class="k">tier accuracy</div><div class="v">{f(tacc)}</div>'
                f'<div class="k">severity MAE</div><div class="v">{f(mae, False)}</div>'
                f'<div class="k">unseen faults flagged</div><div class="v">{f(det)}</div>'
                f'<div class="k">latency / window</div><div class="v">{np.mean(lat) if lat else 0:.2f} ms '
                f'({"ESP32" if ss.source != SOURCES[2] else "laptop"})</div></div>'
                f'<div class="note" style="margin-top:8px">Window-level, unsmoothed truth vs smoothed tier. '
                f'Full held-out evaluation: reports/metrics/device_eval.md</div></div>', unsafe_allow_html=True)


@st.fragment(run_every=0.5)
def live_view() -> None:
    ss = st.session_state
    cfg, meta, p, cat = load_all()
    hp = HealthParams.from_dict(meta.get("health"))
    items, wave = collect(p)
    last, rec = (items[-1] if items else (None, None))
    if ss.source == SOURCES[0] and ss.player and ss.player.current is not None:
        rec = ss.player.current if rec is None else rec
    header(meta, items)
    c1, c2, c3 = st.columns([1.25, 1.0, 1.0])
    with c1:
        health_card(last)
    with c2:
        truth_card(last, rec, hp)
    with c3:
        scoreboard(items, hp)
    c4, c5 = st.columns([1.1, 1.0])
    with c4:
        st.plotly_chart(fig_health(items[-80:], hp), key="health", config={"displayModeBar": False})
    with c5:
        st.plotly_chart(fig_spectrum(wave, p, (last or {}).get("rot_hz")), key="spec", config={"displayModeBar": False})
    c6, c7, c8 = st.columns([0.9, 1.0, 1.1])
    with c6:
        st.plotly_chart(fig_probs(last, meta["class_names"]), key="probs", config={"displayModeBar": False})
    with c7:
        st.plotly_chart(fig_anomaly(items[-80:]), key="anom", config={"displayModeBar": False})
    with c8:
        st.markdown('<div class="sect">Events</div>', unsafe_allow_html=True)
        ev = list(ss.events)[:10]
        if ev:
            st.dataframe(pd.DataFrame(ev), hide_index=True, height=210)
        else:
            st.markdown('<div class="note">No events yet.</div>', unsafe_allow_html=True)
    if last:
        st.caption(f"Last window: DSP {last.get('dsp_ms', 0):.2f} ms · INT8 net {last.get('inference_ms', 0):.3f} ms · "
                   f"K-means {last.get('anomaly_ms', 0):.3f} ms · total {last.get('total_ms', 0):.2f} ms "
                   f"({'measured on the ESP32' if last.get('inference_location') == 'esp32' else 'laptop timing'}) · "
                   f"window {p.window_length} samples = {p.window_length / p.sample_rate_hz:.2f} s, new decision every "
                   f"{p.hop_length / p.sample_rate_hz:.2f} s")


def main() -> None:
    init_state()
    cfg, meta, p, cat = load_all()
    sidebar(cfg, meta, p, cat)
    live_view()


main()
