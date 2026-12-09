"""Project configuration loading and derived DSP constants.

All integer bin ranges used by the feature extractor are derived here ONCE and
exported to ``models/preprocessing.json`` and the firmware headers, so the
Python and C++ implementations never re-derive them independently.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "project.yaml"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIRMWARE_DIR = ROOT / "firmware"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class DspParams:
    """Everything the feature extractor needs. Serialised into preprocessing.json."""

    sample_rate_hz: float
    window_length: int
    hop_length: int
    min_bin: int
    band_bins: tuple[tuple[int, int], ...]  # [start, end) FFT-bin ranges
    band_edges_hz: tuple[tuple[float, float], ...]
    harmonic_tol_bins: int
    num_segments: int
    log_eps: float
    rms_floor_g: float
    lsb_g: float
    max_counts: int
    rot_min_bin: int = 0     # shaft-speed search range (0/0 = feature disabled)
    rot_max_bin: int = 0
    rot_tol_bins: int = 1
    total_energy_floor: float = 1e-12
    window_function: str = "hann_periodic"
    spectrum_scaling: str = "one_sided_amplitude_g"
    feature_names: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_bins(self) -> int:
        return self.window_length // 2 + 1

    @property
    def bin_hz(self) -> float:
        return self.sample_rate_hz / self.window_length

    @property
    def num_features(self) -> int:
        return len(self.feature_names)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "DspParams":
        sig, feat, sen = cfg["signal"], cfg["features"], cfg["sensor"]
        fs = float(sig["sample_rate_hz"])
        n = int(sig["window_length"])
        hop = int(sig["hop_length"])
        if n & (n - 1):
            raise ValueError("window_length must be a power of two (radix-2 FFT)")
        if n % int(feat["num_segments"]):
            raise ValueError("window_length must be divisible by num_segments")
        df = fs / n
        n_bins = n // 2 + 1
        nyq = fs / 2.0
        min_bin = int(math.ceil(float(feat["min_freq_hz"]) / df))
        bands, edges = [], []
        for lo, hi in feat["bands_hz"]:
            lo, hi = float(lo), float(hi)
            if lo >= nyq:
                raise ValueError(f"band {lo}-{hi} Hz lies above Nyquist {nyq} Hz")
            start = max(min_bin, int(math.ceil(lo / df)))
            end = n_bins if hi >= nyq else int(math.ceil(hi / df))
            if end <= start:
                raise ValueError(f"band {lo}-{hi} Hz contains no FFT bins")
            bands.append((start, end))
            edges.append((lo, min(hi, nyq)))
        rot = feat.get("rotation") or {}
        rot_min_bin = int(math.ceil(float(rot["min_hz"]) / df)) if rot else 0
        rot_max_bin = int(math.floor(float(rot["max_hz"]) / df)) if rot else 0
        if rot and not (min_bin <= rot_min_bin < rot_max_bin and 3 * rot_max_bin < n_bins):
            raise ValueError("rotation search range must lie inside the spectrum (and 3x max below Nyquist)")
        params = cls(
            sample_rate_hz=fs,
            window_length=n,
            hop_length=hop,
            min_bin=min_bin,
            band_bins=tuple(bands),
            band_edges_hz=tuple(edges),
            harmonic_tol_bins=int(feat["harmonic_tolerance_bins"]),
            num_segments=int(feat["num_segments"]),
            log_eps=float(feat["log_eps"]),
            rms_floor_g=float(feat["rms_floor_g"]),
            lsb_g=float(sen["lsb_g"]),
            max_counts=int(sen["max_counts"]),
            rot_min_bin=rot_min_bin,
            rot_max_bin=rot_max_bin,
            rot_tol_bins=int(rot.get("tol_bins", 1)) if rot else 1,
        )
        return params.with_feature_names()

    def with_feature_names(self) -> "DspParams":
        from src.dsp.features import feature_names  # local import: avoid cycle

        d = asdict(self)
        d["feature_names"] = tuple(feature_names(self))
        d["band_bins"] = tuple(tuple(b) for b in d["band_bins"])
        d["band_edges_hz"] = tuple(tuple(b) for b in d["band_edges_hz"])
        return DspParams(**d)

    # ---------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["band_bins"] = [list(b) for b in self.band_bins]
        d["band_edges_hz"] = [list(b) for b in self.band_edges_hz]
        d["feature_names"] = list(self.feature_names)
        d["n_bins"] = self.n_bins
        d["bin_hz"] = self.bin_hz
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DspParams":
        keys = cls.__dataclass_fields__.keys()
        kw = {k: d[k] for k in keys if k in d}
        kw["band_bins"] = tuple(tuple(int(v) for v in b) for b in d["band_bins"])
        kw["band_edges_hz"] = tuple(tuple(float(v) for v in b) for b in d["band_edges_hz"])
        kw["feature_names"] = tuple(d.get("feature_names", ()))
        p = cls(**kw)
        return p if p.feature_names else p.with_feature_names()


def class_names(cfg: dict[str, Any], class_set: str | None = None) -> list[str]:
    cs = class_set or cfg["classes"]["active_set"]
    return list(cfg["classes"]["sets"][cs])


def map_label(label: str, cfg: dict[str, Any], class_set: str) -> str | None:
    """Map a recorded label into the requested class set (None = not usable)."""
    names = class_names(cfg, class_set)
    mapped = cfg["classes"].get("maps", {}).get(class_set, {}).get(label)
    if mapped in names:
        return mapped
    if label in names:
        return label
    if class_set == "reduced":
        return cfg["classes"]["reduced_map"].get(label)
    return None


def read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")
