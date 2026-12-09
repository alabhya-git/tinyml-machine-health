"""Standard vibration CSV format, validation, loading, session splits, windowing.

CSV format (one or more sessions per file, one row per sample):

    timestamp_us,ax,ay,az,session_id,label,source

  timestamp_us  integer microseconds since session start (monotonic)
  ax, ay, az    acceleration in g (ADXL345 counts * 0.0039 for real data)
  session_id    unique per independent recording session
  label         OFF | NORMAL | IMBALANCE | LOOSE_MOUNT | ABNORMAL |
                ANOMALY_* (reserved, never trained on)
  source        synthetic | esp32-adxl345 | <public-dataset-name>

Leakage rules enforced here:
  * splits are made over whole SESSIONS, never over windows
  * windows are generated after the split
  * reserved anomaly sessions are kept out of train/val/test known splits
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("timestamp_us", "ax", "ay", "az", "session_id", "label", "source")


class DatasetFormatError(ValueError):
    pass


@dataclass
class Session:
    session_id: str
    label: str
    source: str
    data: np.ndarray  # (L, 3) float g
    timestamps_us: np.ndarray  # (L,)
    path: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def measured_rate_hz(self) -> float:
        if self.n_samples < 2:
            return float("nan")
        span = float(self.timestamps_us[-1] - self.timestamps_us[0])
        return (self.n_samples - 1) * 1e6 / span if span > 0 else float("nan")


# --------------------------------------------------------------------- write
def session_frame(session_id: str, label: str, source: str, data: np.ndarray, fs: float,
                  timestamps_us: np.ndarray | None = None) -> pd.DataFrame:
    n = data.shape[0]
    ts = timestamps_us if timestamps_us is not None else np.rint(np.arange(n) * 1e6 / fs).astype(np.int64)
    return pd.DataFrame(
        {
            "timestamp_us": ts.astype(np.int64),
            "ax": data[:, 0],
            "ay": data[:, 1],
            "az": data[:, 2],
            "session_id": session_id,
            "label": label,
            "source": source,
        }
    )


def write_session_csv(path: str | Path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


# ------------------------------------------------------------------ validate
def validate_frame(df: pd.DataFrame, expected_fs: float | None = None,
                   rate_tolerance: float = 0.03, where: str = "") -> list[str]:
    """Raise DatasetFormatError on fatal problems, return list of warnings."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetFormatError(f"{where}: missing columns {missing}")
    if df.empty:
        raise DatasetFormatError(f"{where}: no rows")
    for c in ("ax", "ay", "az", "timestamp_us"):
        if not np.issubdtype(df[c].dtype, np.number):
            raise DatasetFormatError(f"{where}: column {c} is not numeric")
        if df[c].isna().any():
            raise DatasetFormatError(f"{where}: column {c} contains NaN/empty values")
    warnings: list[str] = []
    for sid, g in df.groupby("session_id", sort=False):
        labels = g["label"].unique()
        if len(labels) != 1:
            raise DatasetFormatError(f"{where}: session {sid} has multiple labels {labels}")
        ts = g["timestamp_us"].to_numpy()
        dts = np.diff(ts)
        if np.any(dts <= 0):
            raise DatasetFormatError(f"{where}: session {sid} timestamps not strictly increasing")
        if expected_fs and len(ts) > 1:
            fs = (len(ts) - 1) * 1e6 / (ts[-1] - ts[0])
            if abs(fs - expected_fs) / expected_fs > rate_tolerance:
                raise DatasetFormatError(
                    f"{where}: session {sid} sample rate {fs:.1f} Hz differs from the model's "
                    f"{expected_fs:.0f} Hz by more than {rate_tolerance:.0%}. Resample or retrain "
                    "with a matching sample_rate_hz; never feed mismatched rates to the model."
                )
            med = np.median(dts)
            gaps = int(np.sum(dts > 1.5 * med))
            if gaps:
                warnings.append(f"{where}: session {sid} has {gaps} timestamp gaps (>1.5x median dt)")
        mx = np.abs(g[["ax", "ay", "az"]].to_numpy()).max()
        if mx > 16.5:
            raise DatasetFormatError(f"{where}: session {sid} |a|={mx:.1f} - values must be in g, not m/s^2 or counts")
    return warnings


# ---------------------------------------------------------------------- load
def load_sessions(paths: Iterable[str | Path] | str | Path, expected_fs: float | None = None,
                  rate_tolerance: float = 0.03, verbose: bool = False) -> list[Session]:
    """Load every *.csv under the given file(s)/dir(s). Files named
    ``manifest.csv`` or starting with ``_`` are skipped."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*.csv") if f.name != "manifest.csv" and not f.name.startswith("_"))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    sessions: dict[str, Session] = {}
    for f in files:
        df = pd.read_csv(f)
        for w in validate_frame(df, expected_fs, rate_tolerance, where=str(f)):
            if verbose:
                print("WARNING", w)
        for sid, g in df.groupby("session_id", sort=False):
            sid = str(sid)
            if sid in sessions:
                raise DatasetFormatError(f"duplicate session_id {sid} in {f} and {sessions[sid].path}")
            sessions[sid] = Session(
                session_id=sid,
                label=str(g["label"].iloc[0]),
                source=str(g["source"].iloc[0]),
                data=g[["ax", "ay", "az"]].to_numpy(dtype=np.float64),
                timestamps_us=g["timestamp_us"].to_numpy(dtype=np.int64),
                path=str(f),
            )
    if not sessions:
        raise DatasetFormatError(f"no sessions found in {list(map(str, paths))}")
    return list(sessions.values())


# --------------------------------------------------------------------- split
def split_sessions(sessions: list[Session], fractions: tuple[float, float, float], seed: int,
                   reserved_labels: Iterable[str] = (), strata=None) -> dict[str, list[Session]]:
    """Stratified split over whole sessions (by label, or by ``strata(session)``
    e.g. label + fault size, so every severity level lands in every split).

    Returns dict with keys train/val/test (known conditions) and ``reserved``
    (anomaly sessions, evaluation only). Every known label with >= 3 sessions
    gets at least one session in each split.
    """
    reserved_labels = set(reserved_labels)
    rng = np.random.default_rng(seed)
    out: dict[str, list[Session]] = {"train": [], "val": [], "test": [], "reserved": []}
    by_label: dict[str, list[Session]] = {}
    for s in sessions:
        if s.label in reserved_labels:
            out["reserved"].append(s)
        else:
            by_label.setdefault(strata(s) if strata else s.label, []).append(s)
    ftr, fva, _ = fractions
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda s: s.session_id)
        order = rng.permutation(len(group))
        group = [group[i] for i in order]
        n = len(group)
        if n < 3:
            raise DatasetFormatError(
                f"label {label} has only {n} session(s); need >= 3 independent sessions "
                "(train/val/test) - record more sessions"
            )
        n_val = max(1, int(round(fva * n)))
        n_test = max(1, n - int(round(ftr * n)) - n_val)
        n_train = n - n_val - n_test
        if n_train < 1:
            n_train, n_test = 1, n - 1 - n_val
        out["train"] += group[:n_train]
        out["val"] += group[n_train:n_train + n_val]
        out["test"] += group[n_train + n_val:]
    ids = [set(s.session_id for s in out[k]) for k in ("train", "val", "test", "reserved")]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not ids[i] & ids[j], "session leakage between splits"
    return out


# ------------------------------------------------------------------- windows
def window_indices(n_samples: int, window: int, hop: int) -> np.ndarray:
    if n_samples < window:
        return np.zeros(0, dtype=np.int64)
    return np.arange(0, n_samples - window + 1, hop, dtype=np.int64)


def make_windows(session: Session, window: int, hop: int) -> np.ndarray:
    starts = window_indices(session.n_samples, window, hop)
    if starts.size == 0:
        return np.zeros((0, window, 3))
    idx = starts[:, None] + np.arange(window)[None, :]
    return session.data[idx]  # (W, window, 3)


def windows_for_sessions(sessions: list[Session], window: int, hop: int):
    """Stack windows of many sessions -> (X_windows, labels, session_ids)."""
    xs, ys, sids = [], [], []
    for s in sessions:
        w = make_windows(s, window, hop)
        if len(w) == 0:
            continue
        xs.append(w)
        ys += [s.label] * len(w)
        sids += [s.session_id] * len(w)
    if not xs:
        return np.zeros((0, window, 3)), np.array([]), np.array([])
    return np.concatenate(xs), np.array(ys), np.array(sids)
