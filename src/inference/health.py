"""Machine-health decision layer: class + severity + anomaly score -> health 0-100 and tier.

THIS FILE DEFINES THE HEALTH CONTRACT. ``firmware/lib/motor_dsp/src/health.cpp``
implements the same arithmetic in float32 (tests/test_firmware_parity.py).

Per window the device has
  probs[K]   class probabilities (index normal_index = healthy machine)
  severity   regression output in [0, 1] (= fraction of the largest fault size
             seen in training, e.g. 35 g of added imbalance mass = 1.0)
  score      K-means distance to the known-condition training data
  thr        calibrated anomaly threshold (99th pct of validation known windows)

1. condition level L in [0, 1]
     unknown = score > thr
     known fault  (argmax != normal):  L_known = severity
     healthy      (argmax == normal):  L_known = 0
     unknown:  L_unk = clamp((score / thr - 1) / (unknown_full_ratio - 1), 0, 1)
               L = max(L_known_if_fault, max(L_unk, unknown_min_level))
     An unknown condition is never reported as HEALTHY: it starts at WATCH.
2. smoothing: L_s = L_s + alpha * (L - L_s)   (first window: L_s = L)
3. health = round(100 * (1 - L_s))
4. tier with hysteresis: upper edges (watch, warning, critical) on L_s; the
   tier only moves DOWN once L_s is below the edge minus `hysteresis`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

TIERS = ("HEALTHY", "WATCH", "WARNING", "CRITICAL")


@dataclass(frozen=True)
class HealthParams:
    watch: float = 0.15
    warning: float = 0.40
    critical: float = 0.70
    hysteresis: float = 0.05
    alpha: float = 0.5
    unknown_full_ratio: float = 3.0   # score = 3 x threshold -> level 1.0
    unknown_min_level: float = 0.20   # an unknown condition is at least WATCH

    @property
    def edges(self) -> tuple[float, float, float]:
        return (self.watch, self.warning, self.critical)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "HealthParams":
        if not d:
            return cls()
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: float(v) for k, v in d.items() if k in keys})


def tier_of_level(level: float, hp: HealthParams) -> int:
    """Tier without hysteresis (used for ground truth and the raw per-window tier)."""
    t = 0
    for i, e in enumerate(hp.edges):
        if level >= e:
            t = i + 1
    return t


def instantaneous_level(pred: int, normal_index: int, severity: float, score: float, thr: float,
                        hp: HealthParams) -> tuple[float, bool]:
    sev = min(max(float(severity), 0.0), 1.0)
    known = 0.0 if pred == normal_index else sev
    unknown = score > thr
    if not unknown:
        return known, False
    ratio = score / thr if thr > 0 else hp.unknown_full_ratio
    lu = min(max((ratio - 1.0) / (hp.unknown_full_ratio - 1.0), 0.0), 1.0)
    return max(known, max(lu, hp.unknown_min_level)), True


class HealthTracker:
    """Streaming smoother + hysteresis tier (identical in firmware)."""

    def __init__(self, hp: HealthParams | None = None):
        self.hp = hp or HealthParams()
        self.reset()

    def reset(self) -> None:
        self.level_s: float | None = None
        self.tier = 0

    def update(self, level: float) -> dict:
        hp = self.hp
        self.level_s = level if self.level_s is None else self.level_s + hp.alpha * (level - self.level_s)
        ls = self.level_s
        up = tier_of_level(ls, hp)
        if up > self.tier:
            self.tier = up
        else:
            while self.tier > 0 and ls < hp.edges[self.tier - 1] - hp.hysteresis:
                self.tier -= 1
        return {"level": float(level), "level_smoothed": float(ls),
                "health": int(round(100.0 * (1.0 - ls))), "tier": TIERS[self.tier], "tier_index": self.tier}


def true_level(label: str, severity: float, normal_label: str = "NORMAL", unknown_level: float | None = None) -> float:
    """Ground-truth condition level from a dataset label (for tier accuracy)."""
    if label == normal_label:
        return 0.0
    if label.startswith("ANOMALY") and unknown_level is not None:
        return unknown_level
    return float(severity)
