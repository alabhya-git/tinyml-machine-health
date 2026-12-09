import numpy as np
import pandas as pd
import pytest

from src.data.dataset import (DatasetFormatError, Session, load_sessions, make_windows, session_frame,
                              split_sessions, validate_frame, window_indices, write_session_csv)


def _frame(n=2000, fs=800.0, sid="s1", label="NORMAL"):
    rng = np.random.default_rng(0)
    data = rng.normal(0, 0.01, (n, 3)) + [0, 0, 1]
    return session_frame(sid, label, "synthetic", data, fs)


def test_roundtrip(tmp_path):
    df = _frame()
    write_session_csv(tmp_path / "a.csv", df)
    s = load_sessions(tmp_path, expected_fs=800)[0]
    assert s.session_id == "s1" and s.label == "NORMAL" and s.n_samples == 2000
    assert abs(s.measured_rate_hz - 800) < 0.5
    assert np.allclose(s.data, df[["ax", "ay", "az"]].to_numpy(), atol=1e-6)


def test_missing_column_rejected():
    with pytest.raises(DatasetFormatError, match="missing columns"):
        validate_frame(_frame().drop(columns=["az"]))


def test_nan_rejected():
    df = _frame()
    df.loc[5, "ax"] = np.nan
    with pytest.raises(DatasetFormatError, match="NaN"):
        validate_frame(df)


def test_non_monotonic_timestamps_rejected():
    df = _frame()
    df.loc[10, "timestamp_us"] = df.loc[9, "timestamp_us"]
    with pytest.raises(DatasetFormatError, match="strictly increasing"):
        validate_frame(df)


def test_sample_rate_mismatch_rejected():
    df = _frame(fs=400.0)
    with pytest.raises(DatasetFormatError, match="sample rate"):
        validate_frame(df, expected_fs=800.0)


def test_wrong_units_rejected():
    df = _frame()
    df["az"] = df["az"] * 9.81 * 2  # m/s^2-ish
    with pytest.raises(DatasetFormatError, match="units|in g"):
        validate_frame(df)


def test_multiple_labels_in_session_rejected():
    df = _frame()
    df.loc[100:, "label"] = "IMBALANCE"
    with pytest.raises(DatasetFormatError, match="multiple labels"):
        validate_frame(df)


def _sessions(per_label=10):
    out = []
    for lab in ("OFF", "NORMAL", "IMBALANCE", "LOOSE_MOUNT", "ANOMALY_RUB"):
        for i in range(per_label):
            out.append(Session(f"{lab}_{i}", lab, "synthetic", np.zeros((2048, 3)), np.arange(2048) * 1250))
    return out


def test_split_isolation_and_stratification():
    sp = split_sessions(_sessions(), (0.6, 0.2, 0.2), seed=1, reserved_labels=["ANOMALY_RUB"])
    ids = {k: {s.session_id for s in v} for k, v in sp.items()}
    keys = list(ids)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not ids[keys[i]] & ids[keys[j]]
    for k in ("train", "val", "test"):
        assert {s.label for s in sp[k]} == {"OFF", "NORMAL", "IMBALANCE", "LOOSE_MOUNT"}
        assert all(not s.label.startswith("ANOMALY") for s in sp[k])
    assert {s.label for s in sp["reserved"]} == {"ANOMALY_RUB"}


def test_split_deterministic():
    a = split_sessions(_sessions(), (0.6, 0.2, 0.2), seed=3)
    b = split_sessions(_sessions(), (0.6, 0.2, 0.2), seed=3)
    assert [s.session_id for s in a["test"]] == [s.session_id for s in b["test"]]


def test_split_requires_three_sessions():
    with pytest.raises(DatasetFormatError, match="only 2"):
        split_sessions(_sessions(per_label=2), (0.6, 0.2, 0.2), seed=0)


def test_windowing_never_crosses_sessions():
    s = Session("x", "NORMAL", "synthetic", np.arange(3000 * 3, dtype=float).reshape(3000, 3), np.arange(3000))
    w = make_windows(s, 1024, 512)
    assert len(w) == len(window_indices(3000, 1024, 512)) == 4
    assert np.array_equal(w[1][0], s.data[512])
    assert w.shape == (4, 1024, 3)
