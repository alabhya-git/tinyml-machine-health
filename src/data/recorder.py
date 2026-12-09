"""Turn a stream of ESP32 COLLECT-mode messages into one labelled CSV session.

Timestamps: the ADXL345 is the sample clock. The firmware reports periodic
sync points (sample index, esp_timer microseconds) in its status messages.
A least-squares line through those points gives the *effective* sample
rate and per-sample timestamps; with < 2 sync points the nominal rate is used
(and flagged in the metadata).
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from src.data.dataset import session_frame
from src.serial_protocol.protocol import RawBatch


class SessionRecorder:
    def __init__(self, label: str, session_id: str, fs_nominal: float, lsb_g: float, source: str = "esp32-adxl345"):
        self.label, self.session_id, self.source = label, session_id, source
        self.fs_nominal, self.lsb_g = fs_nominal, lsb_g
        self.chunks: list[np.ndarray] = []
        self.seqs: list[np.ndarray] = []
        self.expected_seq: int | None = None
        self.gap_samples = 0
        self.gap_events = 0
        self.out_of_order = 0
        self.sync: list[tuple[int, int]] = []
        self.status_first: dict | None = None
        self.status_last: dict | None = None
        self.info: dict | None = None
        self.started = dt.datetime.now(dt.timezone.utc)

    @property
    def n_samples(self) -> int:
        return int(sum(len(c) for c in self.chunks))

    def feed(self, msg) -> None:
        if isinstance(msg, RawBatch):
            seq = np.arange(msg.seq, msg.seq + msg.n, dtype=np.int64)
            if self.expected_seq is not None:
                if msg.seq < self.expected_seq:  # duplicate / device reset
                    self.out_of_order += 1
                    keep = seq >= self.expected_seq
                    if not keep.any():
                        return
                    seq, counts = seq[keep], msg.counts[keep]
                else:
                    counts = msg.counts
                    if msg.seq > self.expected_seq:
                        self.gap_samples += msg.seq - self.expected_seq
                        self.gap_events += 1
            else:
                counts = msg.counts
            self.chunks.append(np.asarray(counts, dtype=np.int16))
            self.seqs.append(seq)
            self.expected_seq = int(seq[-1]) + 1
        elif isinstance(msg, dict):
            t = msg.get("type")
            if t == "status":
                if self.status_first is None:
                    self.status_first = msg
                self.status_last = msg
                if "sync_index" in msg and "sync_time_us" in msg:
                    self.sync.append((int(msg["sync_index"]), int(msg["sync_time_us"])))
            elif t == "info":
                self.info = msg

    def _fit_clock(self, seq: np.ndarray) -> tuple[np.ndarray, float, str]:
        lo, hi = int(seq[0]), int(seq[-1])
        pts = [(i, t) for i, t in self.sync if lo - 4096 <= i <= hi + 4096]
        if len(pts) >= 2:
            idx = np.array([p[0] for p in pts], dtype=np.float64)
            tus = np.array([p[1] for p in pts], dtype=np.float64)
            if np.ptp(idx) > 0:
                b, a = np.polyfit(idx, tus, 1)  # t = a + b*idx
                if b > 0:
                    ts = a + b * seq.astype(np.float64)
                    return np.rint(ts - ts[0]).astype(np.int64), 1e6 / b, "device_sync_fit"
        ts = (seq - seq[0]) * (1e6 / self.fs_nominal)
        return np.rint(ts).astype(np.int64), float("nan"), "nominal_rate_assumed"

    def finalize(self, notes: str = "", mount_id: str = ""):
        if not self.chunks:
            raise RuntimeError("no samples received - is the ESP32 in COLLECT mode and the sensor OK?")
        counts = np.concatenate(self.chunks)
        seq = np.concatenate(self.seqs)
        ts, fs_eff, clock = self._fit_clock(seq)
        data_g = counts.astype(np.float64) * self.lsb_g
        df = session_frame(self.session_id, self.label, self.source, data_g, self.fs_nominal, timestamps_us=ts)
        duration = (ts[-1] - ts[0]) / 1e6 if len(ts) > 1 else 0.0
        clipped = int(np.sum(np.any(np.abs(counts) >= 1023, axis=1)))

        def delta(key):
            if self.status_first and self.status_last and key in self.status_last:
                return int(self.status_last[key]) - int(self.status_first.get(key, 0))
            return None

        meta = {
            "session_id": self.session_id,
            "label": self.label,
            "source": self.source,
            "started_utc": self.started.isoformat(timespec="seconds"),
            "n_samples": int(len(counts)),
            "duration_s": round(duration, 3),
            "nominal_sample_rate_hz": self.fs_nominal,
            "measured_sample_rate_hz": None if np.isnan(fs_eff) else round(float(fs_eff), 3),
            "timestamp_method": clock,
            "gap_events": self.gap_events,
            "gap_samples": int(self.gap_samples),
            "out_of_order_batches": self.out_of_order,
            "clipped_samples": clipped,
            "fifo_overruns_during_session": delta("fifo_overruns"),
            "dropped_samples_during_session": delta("dropped_samples"),
            "mean_g": [round(float(v), 4) for v in data_g.mean(axis=0)],
            "rms_dynamic_g": [round(float(v), 5) for v in data_g.std(axis=0)],
            "units": "g",
            "notes": notes,
            "mount_id": mount_id,
        }
        if self.info:
            meta["device"] = {k: self.info.get(k) for k in (
                "device", "firmware_version", "chip", "flash_bytes", "psram_found", "model_version",
                "sensor_device_id", "sensor_range_g", "sensor_odr_hz", "spi_hz")}
        return df, meta
