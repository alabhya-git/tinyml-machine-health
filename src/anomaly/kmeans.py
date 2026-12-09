"""Feature standardisation + K-means distance anomaly detector.

Semantics (kept deliberately separate from the classifier):
  * The classifier answers "which KNOWN condition is this most like?"
  * The anomaly detector answers "is this window unlike ALL known-condition
    training data?" A confidently-recognised IMBALANCE is a known fault, not
    an unknown anomaly.

Fitting protocol (leakage-free):
  1. scaler fitted on TRAIN windows only (known conditions)
  2. K-means fitted on standardised TRAIN windows only
  3. threshold = percentile of nearest-centroid distance on VALIDATION
     known-condition windows
  4. reserved anomaly sessions are only scored AFTER the threshold is fixed

Inference (numpy here, plain C++ loops in firmware - no ML library needed):
  z = (x - mean) / std ;  score = min_k ||z - c_k||_2 ;  anomaly = score > thr
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FeatureScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, std_floor: float = 1e-6) -> "FeatureScaler":
        x = np.asarray(x, dtype=np.float64)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std < std_floor, 1.0, std)
        # store float32-rounded constants: identical to what firmware uses
        return cls(mean.astype(np.float32).astype(np.float64), std.astype(np.float32).astype(np.float64))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureScaler":
        return cls(np.asarray(d["mean"], dtype=np.float64), np.asarray(d["std"], dtype=np.float64))


@dataclass
class KMeansAnomalyDetector:
    centroids: np.ndarray  # (K, F) in standardised feature space
    threshold: float = float("inf")
    percentile: float = 99.0
    feature_space: str = "standardized_features"

    @classmethod
    def fit(cls, z_train: np.ndarray, n_clusters: int, seed: int = 0) -> "KMeansAnomalyDetector":
        from sklearn.cluster import KMeans

        z = np.asarray(z_train, dtype=np.float64)
        k = int(min(n_clusters, len(z)))
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
        return cls(centroids=km.cluster_centers_.astype(np.float32).astype(np.float64))

    def score(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        single = z.ndim == 1
        z2 = z[None] if single else z
        d2 = ((z2[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        s = np.sqrt(d2.min(axis=1))
        return s[0] if single else s

    def nearest(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        d2 = ((z[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        return d2.argmin(axis=1)

    def calibrate(self, z_val_known: np.ndarray, percentile: float) -> float:
        scores = self.score(z_val_known)
        self.percentile = float(percentile)
        self.threshold = float(np.float32(np.percentile(scores, percentile)))
        return self.threshold

    def is_anomaly(self, z: np.ndarray) -> np.ndarray:
        return self.score(z) > self.threshold

    def to_dict(self) -> dict:
        return {
            "method": "kmeans_min_euclidean_distance",
            "feature_space": self.feature_space,
            "n_clusters": int(self.centroids.shape[0]),
            "n_features": int(self.centroids.shape[1]),
            "centroids": self.centroids.tolist(),
            "threshold": float(self.threshold),
            "threshold_rule": f"{self.percentile:g}th percentile of validation known-condition scores",
            "percentile": self.percentile,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KMeansAnomalyDetector":
        return cls(
            centroids=np.asarray(d["centroids"], dtype=np.float64),
            threshold=float(d["threshold"]),
            percentile=float(d.get("percentile", 99.0)),
            feature_space=d.get("feature_space", "standardized_features"),
        )
