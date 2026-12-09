"""Feature-set construction shared by train / quantize / evaluate scripts."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import DATA_DIR, DspParams, map_label
from src.data.dataset import Session, load_sessions, split_sessions, windows_for_sessions
from src.dsp.features import extract_features

SPLITS = ("train", "val", "test", "reserved")


def processed_path(class_set: str) -> Path:
    return DATA_DIR / "processed" / f"features_{class_set}.npz"


def _load_any(cfg: dict, data_paths: list[str], p: DspParams, verbose: bool) -> list[Session]:
    """CSV session folders, or a MaFaulDa folder (has manifest.csv with a 'subset' column)."""
    from src.data.mafaulda import load_mafaulda_sessions

    sessions: list[Session] = []
    csv_paths = []
    for d in data_paths:
        man = Path(d) / "manifest.csv"
        if man.exists() and "subset" in man.read_text().splitlines()[0]:
            sessions += load_mafaulda_sessions(d, p.sample_rate_hz, p.lsb_g, p.max_counts)
        else:
            csv_paths.append(d)
    if csv_paths:
        sessions += load_sessions(csv_paths, expected_fs=p.sample_rate_hz,
                                  rate_tolerance=cfg["signal"]["sample_rate_tolerance"], verbose=verbose)
    return sessions


def load_for_model(cfg: dict, meta: dict, p: DspParams) -> dict[str, Session]:
    """Sessions of the model's dataset, labels mapped into the model's class set
    exactly as during training (reserved anomaly labels are kept as they are)."""
    reserved = set(cfg["classes"]["reserved_anomaly_labels"])
    out = {}
    for s in _load_any(cfg, meta["dataset"]["paths"], p, verbose=False):
        if s.label not in reserved:
            mapped = map_label(s.label, cfg, meta["class_set"])
            if mapped is None:
                continue
            s.meta.setdefault("original_label", s.label)
            s.label = mapped
        out[s.session_id] = s
    return out


def _strata(s: Session) -> str:
    return f"{s.label}|{s.meta.get('severity_label', '')}"


def build_feature_sets(cfg: dict, data_paths: list[str], class_set: str, p: DspParams,
                       verbose: bool = True) -> dict:
    sessions = _load_any(cfg, data_paths, p, verbose)
    reserved = set(cfg["classes"]["reserved_anomaly_labels"])
    usable: list[Session] = []
    skipped: dict[str, int] = {}
    for s in sessions:
        if s.label in reserved:
            usable.append(s)
            continue
        mapped = map_label(s.label, cfg, class_set)
        if mapped is None:
            skipped[s.label] = skipped.get(s.label, 0) + 1
            continue
        s.meta["original_label"] = s.label
        s.label = mapped
        usable.append(s)
    if skipped and verbose:
        print(f"  skipped sessions with labels not in class set '{class_set}': {skipped}")
    sp = cfg["split"]
    splits = split_sessions(usable, (sp["train"], sp["val"], sp["test"]), sp["seed"], reserved, strata=_strata)
    out: dict = {"session_ids": {}, "sources": sorted({s.source for s in usable})}
    for name in SPLITS:
        xw, y, sid = windows_for_sessions(splits[name], p.window_length, p.hop_length)
        feats = extract_features(xw, p) if len(xw) else np.zeros((0, p.num_features))
        meta = {s.session_id: s.meta for s in splits[name]}
        out[f"X_{name}"] = feats
        out[f"y_{name}"] = y
        out[f"sid_{name}"] = sid
        out[f"sev_{name}"] = np.array([float(meta[i].get("severity", 0.0)) for i in sid], dtype=np.float64)
        out[f"rot_{name}"] = np.array([float(meta[i].get("rot_hz", np.nan)) for i in sid], dtype=np.float64)
        out[f"sevlabel_{name}"] = np.array([str(meta[i].get("severity_label", "")) for i in sid])
        out[f"fault_{name}"] = np.array([str(meta[i].get("fault", "")) for i in sid])
        out["session_ids"][name] = sorted(s.session_id for s in splits[name])
        if verbose:
            labels, counts = np.unique(y, return_counts=True) if len(y) else ([], [])
            desc = ", ".join(f"{l}:{c}" for l, c in zip(labels, counts))
            print(f"  {name:8s} sessions={len(splits[name]):3d} windows={len(y):5d}  [{desc}]")
    return out


def save_feature_sets(fs: dict, class_set: str) -> Path:
    path = processed_path(class_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in fs.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, **arrays)
    return path


def load_feature_sets(class_set: str) -> dict:
    path = processed_path(class_set)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/train.py first")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def encode(y: np.ndarray, class_names: list[str]) -> np.ndarray:
    idx = {n: i for i, n in enumerate(class_names)}
    return np.array([idx[v] for v in y], dtype=np.int64)
