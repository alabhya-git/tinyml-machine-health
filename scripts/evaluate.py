"""Evaluate every model variant on HELD-OUT SESSIONS and write the report.

    python scripts/evaluate.py

Outputs
  reports/metrics/evaluation.json        all numbers below
  reports/metrics/evaluation_report.md   human-readable summary (for slides / video)
  reports/figures/*.png                  confusion matrices, training curves, anomaly scores

Compared: Keras float, TFLite float32, TFLite INT8 (deployed), numpy INT8
reference engine (= firmware fallback), and two baselines (logistic
regression on all features; logistic regression on total RMS only, i.e. an
RMS-threshold classifier).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np

from src.anomaly.kmeans import FeatureScaler, KMeansAnomalyDetector
from src.config import MODELS_DIR, REPORTS_DIR, load_config, read_json, write_json
from src.data.processed import encode, load_feature_sets
from src.inference.pipeline import DecisionSmoother
from src.metrics import anomaly_metrics, classification_metrics, format_confusion


def session_vote(pred: np.ndarray, sids: np.ndarray, y: np.ndarray):
    yt, yp = [], []
    for s in np.unique(sids):
        m = sids == s
        yt.append(int(y[m][0]))
        yp.append(int(np.bincount(pred[m]).argmax()))
    return np.array(yt), np.array(yp)


def smoothed_states(raw: list[str], sids: np.ndarray, window: int, votes: int) -> list[str]:
    out, sm, last = [], DecisionSmoother(window, votes), None
    for r, s in zip(raw, sids):
        if s != last:
            sm.reset()
            last = s
        out.append(sm.update(r))
    return out


def grouped_cross_validation(fs: dict, names: list[str], cfg: dict, folds: int) -> dict:
    """Session-grouped stratified K-fold over ALL known sessions (train+val+test).

    Each fold: scaler + network refit from scratch on the fold's training
    sessions, early stopping on a held-out 20 % of those sessions, scored on
    the fold's unseen sessions. Gives a less split-dependent estimate than a
    single 6-sessions-per-class test split.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    from src.models.classifier import build_multitask, multitask_targets, set_seeds, split_head, train_multitask

    X = np.concatenate([fs["X_train"], fs["X_val"], fs["X_test"]])
    y = np.concatenate([encode(fs[f"y_{s}"], names) for s in ("train", "val", "test")])
    sev = np.concatenate([fs[f"sev_{s}"] for s in ("train", "val", "test")])
    g = np.concatenate([fs["sid_train"], fs["sid_val"], fs["sid_test"]])
    normal_idx = names.index("NORMAL") if "NORMAL" in names else -1
    mc = cfg["model"]
    accs, f1s, run_f1s, maes = [], [], [], []
    outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=cfg["split"]["seed"])
    for k, (tr, te) in enumerate(outer.split(X, y, g)):
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=k)
        itr, iva = next(inner.split(X[tr], y[tr], g[tr]))
        sc = FeatureScaler.fit(X[tr][itr])
        set_seeds(mc["seed"] + k)
        m = build_multitask(X.shape[1], len(names), mc["hidden_units"], mc["dropout"], mc["l2"], mc["learning_rate"],
                            mc.get("severity_weight", 0.5))
        ytr_, yva_ = y[tr][itr], y[tr][iva]
        cnt = np.bincount(ytr_, minlength=len(names)).astype(float)
        cw = {i: (len(ytr_) / (len(cnt) * c)) if c else 0.0 for i, c in enumerate(cnt)}
        train_multitask(m, sc.transform(X[tr][itr]), multitask_targets(ytr_, sev[tr][itr], len(names), normal_idx, cw),
                        sc.transform(X[tr][iva]), multitask_targets(yva_, sev[tr][iva], len(names), normal_idx),
                        mc["max_epochs"], mc["batch_size"], mc["patience"])
        pr, sv = split_head(m.predict(sc.transform(X[te]).astype(np.float32), verbose=0), len(names))
        pred = np.argmax(pr, 1)
        cm = classification_metrics(y[te], pred, names)
        f = y[te] != normal_idx
        maes.append(float(np.mean(np.abs(sv[f] - sev[te][f]))) if f.any() else float("nan"))
        accs.append(cm["accuracy"]); f1s.append(cm["macro_f1"]); run_f1s.append(cm["running_state_macro_f1"])
        print(f"  fold {k + 1}/{folds}: {len(np.unique(g[te]))} unseen sessions  acc={cm['accuracy']:.4f}  "
              f"macroF1={cm['macro_f1']:.4f}  severity MAE={maes[-1]:.4f}")
    return {"folds": folds, "model": "float32 Keras multi-task (same architecture/hyper-parameters)",
            "severity_mae_mean": float(np.nanmean(maes)), "severity_mae_std": float(np.nanstd(maes)),
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
            "running_state_macro_f1_mean": float(np.mean(run_f1s)),
            "per_fold_accuracy": [float(a) for a in accs]}


def plot_confusion(cm, names, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=str(MODELS_DIR))
    ap.add_argument("--cv-folds", type=int, default=5, help="session-grouped CV folds (0 = skip)")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression

    from src.inference.health import TIERS, HealthParams, tier_of_level
    from src.models.classifier import split_head
    from src.models.int8_reference import Int8MLP
    from src.models.tflite_utils import TFLiteClassifier

    mdir = Path(args.models_dir)
    meta = read_json(mdir / "metadata.json")
    pre = read_json(mdir / "preprocessing.json")
    names = meta["class_names"]
    fnames = meta["feature_names"]
    unknown = meta["unknown_state_name"]
    dec = meta["decision"]
    fs = load_feature_sets(meta["class_set"])
    scaler = FeatureScaler.from_dict(pre["scaler"])
    det = KMeansAnomalyDetector.from_dict(read_json(mdir / "anomaly_model.json"))
    z = {s: scaler.transform(fs[f"X_{s}"]) for s in ("train", "val", "test", "reserved")}
    y = {s: encode(fs[f"y_{s}"], names) for s in ("train", "val", "test")}
    figs = REPORTS_DIR / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    keras_model = tf.keras.models.load_model(mdir / "classifier.keras", compile=False)
    f32 = TFLiteClassifier.from_file(mdir / "classifier_float32.tflite")
    i8 = TFLiteClassifier.from_file(mdir / "classifier_int8.tflite")
    ref = Int8MLP.from_tflite((mdir / "classifier_int8.tflite").read_bytes())
    rms_idx = fnames.index("log_rms_total")
    lr_all = LogisticRegression(max_iter=2000).fit(z["train"], y["train"])
    lr_rms = LogisticRegression(max_iter=2000).fit(z["train"][:, [rms_idx]], y["train"])

    K = len(names)
    heads = {
        "keras_float32": lambda a: keras_model.predict(a.astype(np.float32), verbose=0),
        "tflite_float32": lambda a: f32.predict_head(a),
        "tflite_int8": lambda a: i8.predict_head(a),
        "int8_reference_engine": lambda a: ref.predict_head(a),
    }
    probs_of = lambda name, a: split_head(heads[name](a), K)[0]  # noqa: E731
    predictors = {
        "keras_float32": lambda a: np.argmax(probs_of("keras_float32", a), 1),
        "tflite_float32": lambda a: np.argmax(probs_of("tflite_float32", a), 1),
        "tflite_int8": lambda a: np.argmax(probs_of("tflite_int8", a), 1),
        "int8_reference_engine": lambda a: np.argmax(probs_of("int8_reference_engine", a), 1),
        "baseline_logreg_all_features": lambda a: lr_all.predict(a),
        "baseline_rms_threshold": lambda a: lr_rms.predict(a[:, [rms_idx]]),
    }

    report: dict = {"model_version": meta["model_version"], "class_names": names,
                    "trained_on_sources": meta["trained_on_sources"], "synthetic_only": meta["synthetic_only"],
                    "windows": meta["dataset"]["windows"],
                    "sessions": {k: len(v) for k, v in meta["dataset"]["session_ids"].items()},
                    "classification": {}, "notes": []}
    _common.banner("Window-level classification on held-out sessions")
    for name, fn in predictors.items():
        report["classification"][name] = {}
        for split in ("val", "test"):
            m = classification_metrics(y[split], fn(z[split]), names)
            report["classification"][name][split] = m
        t = report["classification"][name]["test"]
        print(f"  {name:30s} test acc={t['accuracy']:.4f}  macroF1={t['macro_f1']:.4f}  "
              f"running-state macroF1={t['running_state_macro_f1']:.4f}   (val acc={report['classification'][name]['val']['accuracy']:.4f})")

    # deployed model details
    deployed = report["classification"]["tflite_int8"]["test"]
    print("\n  Deployed INT8 model - test confusion matrix:")
    print("  " + format_confusion(deployed["confusion_matrix"], names).replace("\n", "\n  "))
    plot_confusion(deployed["confusion_matrix"], names, f"INT8 TFLite - test sessions (n={deployed['n']} windows)",
                   figs / "confusion_int8_test.png")
    plot_confusion(report["classification"]["tflite_int8"]["val"]["confusion_matrix"], names,
                   "INT8 TFLite - validation sessions", figs / "confusion_int8_val.png")
    plot_confusion(report["classification"]["tflite_float32"]["test"]["confusion_matrix"], names,
                   "Float32 TFLite - test sessions", figs / "confusion_float32_test.png")

    # session-level + smoothed streaming decisions
    p8_test = predictors["tflite_int8"](z["test"])
    yt, yp = session_vote(p8_test, fs["sid_test"], y["test"])
    report["session_level_int8_test"] = classification_metrics(yt, yp, names)
    scores_test = det.score(z["test"])
    raw = [unknown if s > det.threshold else names[p] for p, s in zip(p8_test, scores_test)]
    final = smoothed_states(raw, fs["sid_test"], dec["smoothing_window"], dec["min_votes"])
    truth = [names[v] for v in y["test"]]
    report["streaming_int8_test"] = {
        "raw_state_accuracy": float(np.mean([r == t for r, t in zip(raw, truth)])),
        "smoothed_final_state_accuracy": float(np.mean([f == t for f, t in zip(final, truth)])),
        "smoothed_unknown_rate_on_known": float(np.mean([f == unknown for f in final])),
        "smoothing": dec,
    }
    print(f"  session-level (majority) INT8 test accuracy: {report['session_level_int8_test']['accuracy']:.4f} "
          f"({len(yt)} sessions)")
    print(f"  streaming raw-state acc={report['streaming_int8_test']['raw_state_accuracy']:.4f}  "
          f"smoothed final-state acc={report['streaming_int8_test']['smoothed_final_state_accuracy']:.4f}")

    # quantisation agreement
    agree = float(np.mean(predictors["tflite_int8"](z["test"]) == predictors["tflite_float32"](z["test"])))
    p_f = probs_of("tflite_float32", z["test"])
    p_q = probs_of("tflite_int8", z["test"])
    report["quantization"] = {
        "float32_size_bytes": f32.size_bytes,
        "int8_size_bytes": i8.size_bytes,
        "int8_vs_float32_argmax_agreement_test": agree,
        "max_abs_probability_diff_test": float(np.max(np.abs(p_f - p_q))),
        "mean_abs_probability_diff_test": float(np.mean(np.abs(p_f - p_q))),
        "accuracy_delta_int8_minus_float32": deployed["accuracy"] - report["classification"]["tflite_float32"]["test"]["accuracy"],
    }

    # severity regression + health tiers (deployed INT8 model)
    _common.banner("Severity regression + health tiers (INT8, held-out sessions)")
    hp = HealthParams.from_dict(meta.get("health"))
    normal_idx = names.index("NORMAL") if "NORMAL" in names else -1
    _, sev_q = split_head(heads["tflite_int8"](z["test"]), K)
    _, sev_f = split_head(heads["tflite_float32"](z["test"]), K)
    sev_t = fs["sev_test"]
    fault = y["test"] != normal_idx
    sev_rep = {"definition": meta.get("training", {}).get("severity_definition", ""),
               "mae_int8_fault_windows": float(np.mean(np.abs(sev_q - sev_t)[fault])) if fault.any() else None,
               "mae_float32_fault_windows": float(np.mean(np.abs(sev_f - sev_t)[fault])) if fault.any() else None,
               "by_size": {}}
    for lab in sorted(set(zip(fs["y_test"][fault], fs["sevlabel_test"][fault]))):
        mk = (fs["y_test"] == lab[0]) & (fs["sevlabel_test"] == lab[1])
        sev_rep["by_size"][f"{lab[0]} {lab[1]}"] = {"true": float(sev_t[mk][0]), "pred_mean": float(sev_q[mk].mean()),
                                                     "pred_std": float(sev_q[mk].std()), "mae": float(np.mean(np.abs(sev_q[mk] - sev_t[mk])))}
    # per-window (unsmoothed) tier from the INT8 outputs vs ground truth tier
    pred_q = predictors["tflite_int8"](z["test"])
    lvl = np.where(pred_q == normal_idx, 0.0, np.clip(sev_q, 0, 1))
    unk = scores_test > det.threshold
    lvl = np.where(unk, np.maximum(lvl, np.maximum(hp.unknown_min_level, np.clip((scores_test / det.threshold - 1) / (hp.unknown_full_ratio - 1), 0, 1))), lvl)
    tier_p = np.array([tier_of_level(v, hp) for v in lvl])
    tier_t = np.array([tier_of_level(0.0 if yy == normal_idx else v, hp) for yy, v in zip(y["test"], sev_t)])
    sev_rep["tier_accuracy_window"] = float(np.mean(tier_p == tier_t))
    sev_rep["tier_within_one_window"] = float(np.mean(np.abs(tier_p - tier_t) <= 1))
    sev_rep["tier_confusion"] = {"labels": list(TIERS), "matrix": [[int(np.sum((tier_t == a) & (tier_p == b))) for b in range(4)] for a in range(4)]}
    report["severity"] = sev_rep
    print(f"  severity MAE (fault windows): int8={sev_rep['mae_int8_fault_windows']:.4f} float32={sev_rep['mae_float32_fault_windows']:.4f}")
    for k_, v_ in sev_rep["by_size"].items():
        print(f"    {k_:24s} true={v_['true']:.2f}  pred={v_['pred_mean']:.2f}+/-{v_['pred_std']:.2f}  MAE={v_['mae']:.3f}")
    print(f"  tier accuracy (per window, unsmoothed): {sev_rep['tier_accuracy_window']:.4f}  within one tier: {sev_rep['tier_within_one_window']:.4f}")
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    keys = list(sev_rep["by_size"].keys())
    data_ = [sev_q[(fs["y_test"] == k_.split(" ")[0]) & (fs["sevlabel_test"] == k_.split(" ")[1])] for k_ in keys]
    ax.boxplot(data_, showfliers=False)
    ax.scatter(range(1, len(keys) + 1), [sev_rep["by_size"][k_]["true"] for k_ in keys], marker="x", color="#e4572e",
               zorder=3, label="true severity")
    ax.set_xticks(range(1, len(keys) + 1), [k_.replace("MISALIGNMENT", "MIS").replace("IMBALANCE", "IMB") for k_ in keys],
                  rotation=40, ha="right", fontsize=7)
    for e_ in hp.edges:
        ax.axhline(e_, color="grey", lw=0.6, ls=":")
    ax.set_ylabel("predicted severity (INT8)")
    ax.set_title("Severity regression on held-out recordings (dotted = tier edges)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "severity_int8_test.png")
    plt.close(fig)

    # anomaly detection
    _common.banner("Anomaly detection (threshold fixed on validation known sessions)")
    s_val = det.score(z["val"])
    s_res = det.score(z["reserved"]) if len(z["reserved"]) else np.zeros(0)
    am = anomaly_metrics(scores_test, s_res, det.threshold)
    am["false_positive_rate_val_known"] = float(np.mean(s_val > det.threshold))
    am["per_reserved_type"] = {}
    for lab in np.unique(fs["y_reserved"]) if len(s_res) else []:
        m = fs["y_reserved"] == lab
        cls_pred = predictors["tflite_int8"](z["reserved"][m])
        am["per_reserved_type"][str(lab)] = {
            "windows": int(m.sum()),
            "sessions": int(len(np.unique(fs["sid_reserved"][m]))),
            "detection_rate": float(np.mean(s_res[m] > det.threshold)),
            "median_score": float(np.median(s_res[m])),
            "classifier_labels_assigned": {names[k]: int(np.sum(cls_pred == k)) for k in range(len(names))},
        }
    am["false_positive_rate_test_known_per_class"] = {
        names[k]: float(np.mean(scores_test[y["test"] == k] > det.threshold)) for k in range(len(names))
    }
    report["anomaly"] = am
    print(f"  threshold={det.threshold:.3f}  FPR val known={am['false_positive_rate_val_known']:.3f}  "
          f"FPR test known={am['false_positive_rate_known']:.3f}  ROC-AUC={am.get('roc_auc', float('nan')):.3f}")
    for lab, d in am["per_reserved_type"].items():
        print(f"  {lab:16s} detection={d['detection_rate']:.3f} ({d['windows']} windows / {d['sessions']} sessions)"
              f"  classifier said: {d['classifier_labels_assigned']}")

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    bins = np.linspace(0, max(np.percentile(np.r_[scores_test, s_res], 99.5), det.threshold * 1.5), 50)
    ax.hist(scores_test, bins=bins, alpha=0.7, label="test known conditions", color="#3a7bd5")
    if len(s_res):
        ax.hist(s_res, bins=bins, alpha=0.6, label="reserved anomalies (unseen)", color="#e4572e")
    ax.axvline(det.threshold, color="k", ls="--", lw=1.2, label=f"threshold {det.threshold:.2f}")
    ax.set_xlabel("K-means distance (standardised feature space)")
    ax.set_ylabel("windows")
    ax.legend(fontsize=7)
    ax.set_title("Anomaly score distribution (held-out sessions)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "anomaly_scores.png")
    plt.close(fig)

    hist_path = REPORTS_DIR / "metrics" / "training_history.json"
    if hist_path.exists():
        h = read_json(hist_path)
        fig, axs = plt.subplots(1, 2, figsize=(8, 3), dpi=150)
        axs[0].plot(h["loss"], label="train")
        axs[0].plot(h["val_loss"], label="val")
        axs[0].set_title("loss", fontsize=9)
        axs[1].plot(h["accuracy"], label="train")
        axs[1].plot(h["val_accuracy"], label="val")
        axs[1].set_title("accuracy", fontsize=9)
        for a in axs:
            a.set_xlabel("epoch")
            a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "training_curves.png")
        plt.close(fig)

    if args.cv_folds > 1:
        _common.banner(f"Session-grouped {args.cv_folds}-fold cross-validation (retrains the network per fold)")
        report["cross_validation"] = grouped_cross_validation(fs, names, load_config(), args.cv_folds)
        cv = report["cross_validation"]
        print(f"  CV accuracy {cv['accuracy_mean']:.4f} +/- {cv['accuracy_std']:.4f}   "
              f"macro F1 {cv['macro_f1_mean']:.4f} +/- {cv['macro_f1_std']:.4f}")

    if meta["synthetic_only"]:
        report["notes"].append("All numbers are on SIMULATED data. They validate the pipeline, not real-fan performance.")
    if "mafaulda" in meta["trained_on_sources"]:
        report["notes"].append("Data: MaFaulDa (SMT/UFRJ) real machinery-fault-simulator recordings, underhang triaxial "
                               "accelerometer resampled 50 kHz -> 3200 Hz (anti-aliased) and quantised like the ADXL345. "
                               "Results are for that rig; a different machine needs its own data (or the on-device LEARN baseline).")
    report["notes"].append("Splits are by whole recording session; no window of a test session was seen in training.")
    report["notes"].append(f"Reserved anomaly types were never used for training, scaling, clustering or threshold selection.")
    write_json(REPORTS_DIR / "metrics" / "evaluation.json", report)
    write_markdown(report, REPORTS_DIR / "metrics" / "evaluation_report.md")
    print(f"\nWrote reports/metrics/evaluation.json, evaluation_report.md and figures in reports/figures/")


def write_markdown(r: dict, path: Path) -> None:
    names = r["class_names"]
    L = [f"# Evaluation report - model `{r['model_version']}`", ""]
    if r["synthetic_only"]:
        L += ["> **All results below are on SIMULATED vibration data.** They demonstrate that the pipeline",
              "> works end-to-end; they say nothing about accuracy on the physical fan.", ""]
    L += [f"Held-out sessions: {r['sessions']}  ", f"Windows: {r['windows']}", "",
          "## Window-level classification (test sessions)", "",
          "| Model | Accuracy | Macro F1 | Running-state macro F1 | Val accuracy |", "|---|---|---|---|---|"]
    for name, d in r["classification"].items():
        t, v = d["test"], d["val"]
        L.append(f"| {name} | {t['accuracy']:.4f} | {t['macro_f1']:.4f} | {t['running_state_macro_f1']:.4f} | {v['accuracy']:.4f} |")
    dep = r["classification"]["tflite_int8"]["test"]
    L += ["", "## Deployed INT8 model - per class (test)", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for c in names:
        pc = dep["per_class"][c]
        L.append(f"| {c} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |")
    L += ["", "Confusion matrix (rows = true, columns = predicted):", "", "```", format_confusion(dep["confusion_matrix"], names), "```"]
    q = r["quantization"]
    L += ["", "## Quantisation", "",
          f"- float32 TFLite: {q['float32_size_bytes']} bytes, INT8 TFLite: {q['int8_size_bytes']} bytes",
          f"- INT8 vs float32 argmax agreement (test): {q['int8_vs_float32_argmax_agreement_test']:.4f}",
          f"- max |p_float - p_int8|: {q['max_abs_probability_diff_test']:.4f}; mean: {q['mean_abs_probability_diff_test']:.4f}",
          f"- accuracy change from quantisation: {q['accuracy_delta_int8_minus_float32']:+.4f}"]
    if "cross_validation" in r:
        cv = r["cross_validation"]
        L += ["", f"## Session-grouped {cv['folds']}-fold cross-validation (more reliable than the single test split)", "",
              f"- accuracy: **{cv['accuracy_mean']:.4f} +/- {cv['accuracy_std']:.4f}** (per fold: "
              + ", ".join(f"{a:.3f}" for a in cv["per_fold_accuracy"]) + ")",
              f"- macro F1: {cv['macro_f1_mean']:.4f} +/- {cv['macro_f1_std']:.4f}; running-state macro F1: {cv['running_state_macro_f1_mean']:.4f}",
              f"- severity MAE: {cv.get('severity_mae_mean', float('nan')):.4f} +/- {cv.get('severity_mae_std', float('nan')):.4f}",
              f"- model: {cv['model']}"]
    if "severity" in r:
        sv = r["severity"]
        L += ["", "## Severity regression and health tiers (deployed INT8 model, test recordings)", "",
              f"Severity = {sv['definition']}.", "",
              f"- severity MAE on fault windows: **{sv['mae_int8_fault_windows']:.4f}** (float32: {sv['mae_float32_fault_windows']:.4f})",
              f"- tier accuracy per window (unsmoothed): **{sv['tier_accuracy_window']:.4f}**, within one tier: {sv['tier_within_one_window']:.4f}",
              "", "| condition | true severity | predicted (mean +/- sd) | MAE |", "|---|---|---|---|"]
        L += [f"| {k} | {v['true']:.2f} | {v['pred_mean']:.2f} +/- {v['pred_std']:.2f} | {v['mae']:.3f} |" for k, v in sv["by_size"].items()]
        tc = sv["tier_confusion"]
        L += ["", "Tier confusion (rows = true tier from the real fault size, columns = predicted):", "",
              "| | " + " | ".join(tc["labels"]) + " |", "|---|" + "---|" * len(tc["labels"])]
        L += [f"| {a} | " + " | ".join(str(v) for v in row) + " |" for a, row in zip(tc["labels"], tc["matrix"])]
    s = r["streaming_int8_test"]
    L += ["", "## Streaming decisions (INT8 + anomaly + smoothing, test sessions)", "",
          f"- session-level majority accuracy: {r['session_level_int8_test']['accuracy']:.4f}",
          f"- raw per-window state accuracy: {s['raw_state_accuracy']:.4f}",
          f"- smoothed final-state accuracy: {s['smoothed_final_state_accuracy']:.4f} "
          f"(window={s['smoothing']['smoothing_window']}, votes={s['smoothing']['min_votes']})"]
    a = r["anomaly"]
    L += ["", "## Anomaly detection (K-means distance)", "",
          f"- threshold: {a['threshold']:.3f} (fixed on validation known-condition windows)",
          f"- false-positive rate: validation known {a['false_positive_rate_val_known']:.3f}, test known {a['false_positive_rate_known']:.3f}",
          f"- ROC-AUC (test known vs reserved): {a.get('roc_auc', float('nan')):.3f}", "",
          "| Reserved type (never trained on) | Windows | Sessions | Detection rate | Classifier labelled them as |", "|---|---|---|---|---|"]
    for lab, d in a["per_reserved_type"].items():
        L.append(f"| {lab} | {d['windows']} | {d['sessions']} | {d['detection_rate']:.3f} | {d['classifier_labels_assigned']} |")
    L += ["", "Detection of these reserved scenarios does **not** imply detection of all possible motor faults.", "",
          "## Notes", ""] + [f"- {n}" for n in r["notes"]]
    L += ["", "Figures: `reports/figures/confusion_int8_test.png`, `severity_int8_test.png`, `anomaly_scores.png`, `training_curves.png`",
          "", "On-device (ESP32) results from streamed recordings: `reports/metrics/device_eval.md` (scripts/stream_eval.py)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
