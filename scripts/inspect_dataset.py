"""Exploratory analysis of a recorded (or synthetic) dataset BEFORE training.

    python scripts/inspect_dataset.py --data data/recorded
    python scripts/inspect_dataset.py --data data/synthetic/sessions

Prints per-label session counts / durations / measured sample rates / clipping,
plots a representative window + spectrum per label, a 2-D PCA of the features,
and runs a quick session-grouped cross-validated logistic regression for the
four-class and the reduced class sets so you can decide - with evidence -
whether IMBALANCE vs LOOSE_MOUNT is actually distinguishable on your fan.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np

from src.config import DATA_DIR, REPORTS_DIR, DspParams, load_config, map_label
from src.data.dataset import load_sessions, make_windows
from src.dsp.features import combined_spectrum, extract_features


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=None)
    ap.add_argument("--out", default=str(REPORTS_DIR / "figures"))
    args = ap.parse_args()
    data = args.data or ([str(DATA_DIR / "recorded")] if any((DATA_DIR / "recorded").rglob("*.csv"))
                         else [str(DATA_DIR / "synthetic" / "sessions")])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = DspParams.from_config(cfg)
    sessions = load_sessions(data, expected_fs=None, verbose=True)
    tag = Path(data[0]).name
    _common.banner(f"Dataset summary: {', '.join(data)}")
    labels = sorted({s.label for s in sessions})
    for lab in labels:
        ss = [s for s in sessions if s.label == lab]
        rates = [s.measured_rate_hz for s in ss]
        clip = sum(int(np.sum(np.abs(s.data) >= p.max_counts * p.lsb_g - 1e-9)) for s in ss)
        dur = sum(s.n_samples for s in ss) / p.sample_rate_hz
        print(f"  {lab:16s} sessions={len(ss):3d}  total={dur:7.1f} s  fs={np.min(rates):6.1f}-{np.max(rates):6.1f} Hz"
              f"  clipped samples={clip}  mean|g|={np.mean([np.linalg.norm(s.data.mean(0)) for s in ss]):.3f}")
        if len(ss) < 5:
            print(f"    -> only {len(ss)} sessions: record more independent sessions (restart fan, re-mount sensor)")
    bad = [s for s in sessions if abs(s.measured_rate_hz - p.sample_rate_hz) / p.sample_rate_hz > cfg["signal"]["sample_rate_tolerance"]]
    if bad:
        print(f"  WARNING: {len(bad)} sessions deviate from {p.sample_rate_hz} Hz: {[s.session_id for s in bad][:5]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(len(labels), 2, figsize=(11, 2.3 * len(labels)), dpi=110, squeeze=False)
    cols = ("#257de0", "#f47230", "#00b894")
    for i, lab in enumerate(labels):
        s = [s for s in sessions if s.label == lab][0]
        w = make_windows(s, p.window_length, p.hop_length)
        if not len(w):
            continue
        win = w[len(w) // 2]
        t = np.arange(p.window_length) / p.sample_rate_hz
        d = win - win.mean(0)
        for a in range(3):
            axs[i, 0].plot(t, d[:, a], lw=0.7, color=cols[a], label="XYZ"[a])
        axs[i, 0].set_title(f"{lab} - {s.session_id} (mean removed)", fontsize=8)
        axs[i, 0].set_ylabel("g", fontsize=8)
        f, amp = combined_spectrum(win, p)
        axs[i, 1].semilogy(f[1:], amp[1:] + 1e-7, lw=0.8, color="#257de0")
        axs[i, 1].set_title(f"{lab} - combined amplitude spectrum", fontsize=8)
    axs[0, 0].legend(fontsize=7, loc="upper right")
    axs[-1, 0].set_xlabel("time (s)")
    axs[-1, 1].set_xlabel("frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out / f"inspect_{tag}_windows.png")
    plt.close(fig)

    X, y, g = [], [], []
    for s in sessions:
        w = make_windows(s, p.window_length, p.hop_length)
        if len(w):
            X.append(extract_features(w, p))
            y += [s.label] * len(w)
            g += [s.session_id] * len(w)
    X, y, g = np.concatenate(X), np.array(y), np.array(g)
    z = StandardScaler().fit_transform(X)
    pc = PCA(2).fit_transform(z)
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
    for lab in labels:
        m = y == lab
        ax.scatter(pc[m, 0], pc[m, 1], s=6, alpha=0.6, label=lab)
    ax.legend(fontsize=7)
    ax.set_title("Feature PCA (windows coloured by label)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"inspect_{tag}_pca.png")
    plt.close(fig)

    _common.banner("Separability check: session-grouped CV logistic regression")
    reserved = set(cfg["classes"]["reserved_anomaly_labels"])
    for cs in cfg["classes"]["sets"]:
        yy = np.array([map_label(v, cfg, cs) if v not in reserved else None for v in y], dtype=object)
        m = np.array([v is not None for v in yy])
        if len(set(yy[m])) < 2 or len(np.unique(g[m])) < 3:
            print(f"  {cs:10s} not enough labelled sessions")
            continue
        k = min(5, len(np.unique(g[m])))
        pred = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                                 X[m], yy[m].astype(str), groups=g[m], cv=GroupKFold(k))
        f1 = f1_score(yy[m].astype(str), pred, average="macro")
        print(f"  {cs:10s} classes={sorted(set(map(str, yy[m])))}  macro-F1={f1:.3f}  ({k}-fold, grouped by session)")
    print("\nGuidance: if four_class macro-F1 is far below the reduced set, IMBALANCE vs LOOSE_MOUNT is not\n"
          "reliably separable on this rig -> set classes.active_set: reduced in config/project.yaml and retrain.")
    print(f"Figures: {out / f'inspect_{tag}_windows.png'}, {out / f'inspect_{tag}_pca.png'}")


if __name__ == "__main__":
    main()
