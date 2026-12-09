"""End-to-end laptop inference: samples -> windows -> features -> INT8 model ->
anomaly score -> decision smoothing. Same semantics as the ESP32 firmware
(see firmware/src/main.cpp + firmware/lib/motor_dsp/src/decision.cpp).

Decision rule (identical in firmware):
  raw_state   = UNKNOWN_ANOMALY if anomaly_score > threshold else predicted_class
  final_state = majority of the last `smoothing_window` raw states, adopted only
                when it has >= `min_votes` votes (ties -> most recent); otherwise
                the previous final_state is kept.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np

from src.anomaly.kmeans import FeatureScaler, KMeansAnomalyDetector
from src.config import MODELS_DIR, DspParams, read_json
from src.dsp.features import extract_features
from src.inference.health import HealthParams, HealthTracker, instantaneous_level


class DecisionSmoother:
    def __init__(self, window: int = 3, min_votes: int = 2):
        self.window, self.min_votes = int(window), int(min_votes)
        self.history: deque[str] = deque(maxlen=self.window)
        self.final: str | None = None

    def reset(self) -> None:
        self.history.clear()
        self.final = None

    def update(self, raw_state: str) -> str:
        self.history.append(raw_state)
        best, best_count, best_last = None, 0, -1
        hist = list(self.history)
        for state in set(hist):
            count = hist.count(state)
            last = max(i for i, s in enumerate(hist) if s == state)
            if count > best_count or (count == best_count and last > best_last):
                best, best_count, best_last = state, count, last
        if best_count >= self.min_votes:
            self.final = best
        elif self.final is None:
            self.final = raw_state
        return self.final


class StreamingWindower:
    """Accumulates samples; yields a full window every `hop` new samples."""

    def __init__(self, window: int, hop: int):
        self.window, self.hop = window, hop
        self.buf = np.zeros((0, 3))
        self.total = 0
        self._next_end = window

    def reset(self) -> None:
        self.buf = np.zeros((0, 3))
        self.total = 0
        self._next_end = self.window

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        samples = np.asarray(samples, dtype=np.float64).reshape(-1, 3)
        self.buf = np.concatenate([self.buf, samples])
        self.total += len(samples)
        out = []
        while self.total >= self._next_end:
            start_in_buf = len(self.buf) - (self.total - self._next_end) - self.window
            out.append(self.buf[start_in_buf:start_in_buf + self.window].copy())
            self._next_end += self.hop
        keep = self.window + self.hop
        if len(self.buf) > keep:
            self.buf = self.buf[-keep:]
        return out


class MotorMonitor:
    """Loads exported artifacts and runs the exact deployment pipeline on the host."""

    BACKENDS = ("int8", "float32", "int8_reference")

    def __init__(self, models_dir: str | Path = MODELS_DIR, backend: str = "int8"):
        from src.models.tflite_utils import TFLiteClassifier

        self.models_dir = Path(models_dir)
        self.meta = read_json(self.models_dir / "metadata.json")
        pre = read_json(self.models_dir / "preprocessing.json")
        self.dsp = DspParams.from_dict(pre["dsp"])
        self.scaler = FeatureScaler.from_dict(pre["scaler"])
        self.detector = KMeansAnomalyDetector.from_dict(read_json(self.models_dir / "anomaly_model.json"))
        self.class_names: list[str] = list(self.meta["class_names"])
        self.unknown_name: str = self.meta.get("unknown_state_name", "UNKNOWN_ANOMALY")
        dec = self.meta.get("decision", {"smoothing_window": 3, "min_votes": 2})
        self.smoother = DecisionSmoother(dec["smoothing_window"], dec["min_votes"])
        self.health_params = HealthParams.from_dict(self.meta.get("health"))
        self.health = HealthTracker(self.health_params)
        self.still_rms_g = float(self.meta.get("health", {}).get("still_rms_g", 0.0))
        self.normal_index = int(self.meta.get("normal_class_index", -1))
        fn = list(self.dsp.feature_names)
        self.rot_index = fn.index("rot_freq_hz") if "rot_freq_hz" in fn else -1
        self.rms_index = fn.index("log_rms_total")
        self.multitask = bool(self.meta.get("training", {}).get("multitask", False))
        if backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}")
        self.backend = backend
        if backend == "int8_reference":
            from src.models.int8_reference import Int8MLP

            data = (self.models_dir / "classifier_int8.tflite").read_bytes()
            self.model = Int8MLP.from_tflite(data)
            self.model_size = len(data)
            self.runtime = "numpy integer reference engine"
        else:
            fname = "classifier_int8.tflite" if backend == "int8" else "classifier_float32.tflite"
            self.model = TFLiteClassifier.from_file(self.models_dir / fname)
            self.model_size = self.model.size_bytes
            self.runtime = self.model.runtime
        self.windower = StreamingWindower(self.dsp.window_length, self.dsp.hop_length)
        self.window_index = 0

    # ------------------------------------------------------------------ api
    @property
    def model_version(self) -> str:
        return self.meta.get("model_version", "unknown")

    def reset(self) -> None:
        self.smoother.reset()
        self.health.reset()
        self.windower.reset()
        self.window_index = 0

    def analyze_window(self, window_g: np.ndarray) -> dict:
        """Stateless analysis of one window (no smoothing)."""
        t0 = time.perf_counter()
        feats = extract_features(window_g, self.dsp)
        t1 = time.perf_counter()
        z = self.scaler.transform(feats)
        severity = 0.0
        if self.multitask:
            from src.models.classifier import split_head

            head = self.model.predict_head(z) if hasattr(self.model, "predict_head") else self.model.predict_proba(z)
            pr, sv = split_head(head, len(self.class_names))
            probs, severity = pr[0], float(sv[0])
        else:
            probs = self.model.predict_proba(z)[0]
        t2 = time.perf_counter()
        score = float(self.detector.score(z))
        nearest = int(self.detector.nearest(z)[0])
        t3 = time.perf_counter()
        idx = int(np.argmax(probs))
        thr = float(self.detector.threshold)
        level, is_anom = instantaneous_level(idx, self.normal_index, severity, score, thr, self.health_params)
        still = bool(10 ** feats[self.rms_index] < self.still_rms_g)
        if still:
            level = 0.0
        dev = z - self.detector.centroids[nearest]
        top = int(np.argmax(np.abs(dev)))
        pred = self.class_names[idx]
        return {
            "predicted_class": pred,
            "predicted_index": idx,
            "probabilities": [float(v) for v in probs],
            "class_names": self.class_names,
            "confidence": float(probs[idx]),
            "severity": severity,
            "level": float(level),
            "still": still,
            "rot_hz": float(feats[self.rot_index]) if self.rot_index >= 0 else 0.0,
            "top_feature": self.dsp.feature_names[top],
            "top_sigma": float(dev[top]),
            "anomaly_score": score,
            "anomaly_threshold": float(self.detector.threshold),
            "is_anomaly": is_anom,
            "raw_state": self.unknown_name if is_anom else pred,
            "features": feats,
            "dsp_ms": (t1 - t0) * 1e3,
            "inference_ms": (t2 - t1) * 1e3,
            "anomaly_ms": (t3 - t2) * 1e3,
            "total_ms": (t3 - t0) * 1e3,
        }

    def process_window(self, window_g: np.ndarray, source: str = "laptop") -> dict:
        r = self.analyze_window(window_g)
        r["final_state"] = self.smoother.update(r["raw_state"])
        r.update(self.health.update(r["level"]))
        r["condition"] = ("NO VIBRATION" if r["still"] else
                          "UNKNOWN" if r["final_state"] == self.unknown_name else r["final_state"])
        r.update(
            {
                "type": "prediction",
                "timestamp_ms": int(time.time() * 1000),
                "source": source,
                "device": "laptop",
                "inference_location": "laptop",
                "backend": f"{self.backend} ({self.runtime})",
                "model_version": self.model_version,
                "window_index": self.window_index,
                "sample_rate_hz": self.dsp.sample_rate_hz,
                "dropped_samples": 0,
                "sensor_status": "SIMULATED" if source.startswith("sim") else "N/A",
            }
        )
        self.window_index += 1
        return r

    def push_samples(self, samples_g: np.ndarray, source: str = "laptop") -> list[dict]:
        return [self.process_window(w, source) for w in self.windower.push(samples_g)]
