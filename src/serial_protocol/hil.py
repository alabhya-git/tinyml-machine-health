"""Demo / evaluation player for hardware-in-the-loop streaming.

A background thread plays a playlist of held-out recordings into the ESP32
(STREAM mode) and records every device prediction together with the ground
truth of the recording that produced it. The dashboard only reads the deques.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.serial_protocol.stream_client import StreamClient

FULL_SCALE = {"IMBALANCE": (35.0, "g"), "MISALIGNMENT": (2.0, "mm"), "MISALIGN_H": (2.0, "mm"), "MISALIGN_V": (1.90, "mm")}


@dataclass(eq=False)  # identity equality: holds numpy arrays (UI widgets compare options)
class Recording:
    session_id: str
    label: str
    severity: float
    severity_label: str
    fault: str
    rot_hz: float
    split: str
    counts: np.ndarray = field(repr=False)

    @property
    def title(self) -> str:
        if self.label == "NORMAL":
            return f"Normal @ {self.rot_hz * 60:.0f} rpm"
        if self.label.startswith("ANOMALY"):
            return f"UNSEEN {self.fault.replace('_', ' ')} @ {self.rot_hz * 60:.0f} rpm"
        return f"{self.label.title()} {self.severity_label} @ {self.rot_hz * 60:.0f} rpm"


def catalogue(sessions, meta: dict, lsb_g: float) -> list[Recording]:
    """Held-out (test + reserved) recordings only - never a training recording."""
    ids = meta["dataset"]["session_ids"]
    out = []
    for split in ("test", "reserved"):
        for sid in ids.get(split, []):
            s = sessions.get(sid)
            if s is None:
                continue
            out.append(Recording(sid, s.label, float(s.meta.get("severity", 0.0)), s.meta.get("severity_label", ""),
                                 s.meta.get("fault", ""), float(s.meta.get("rot_hz", 0.0)), split,
                                 np.rint(s.data / lsb_g).astype(np.int32)))
    return out


# Scripted story: healthy -> growing imbalance -> misalignment -> unseen bearing fault -> healthy.
# For each step, the held-out recording whose speed is closest to rpm_hz (fixed rule, not by outcome).
def demo_playlist(cat: list[Recording], rpm_hz: float = 30.0, web: bool = False) -> list[Recording]:
    """web=True: 10/20/35 g imbalance steps (6 g, the dataset's smallest fault, sits on the WATCH
    edge and is shown separately as the detection limit). The firmware's built-in story uses 6/15/25/35 g."""
    return _playlist(cat, rpm_hz, web)


def _playlist(cat, rpm_hz, web):
    mis = "MISALIGN_H" if any(r.label == "MISALIGN_H" for r in cat) else "MISALIGNMENT"
    imb = [("IMBALANCE", "10g"), ("IMBALANCE", "20g"), ("IMBALANCE", "35g")] if web else           [("IMBALANCE", "6g"), ("IMBALANCE", "15g"), ("IMBALANCE", "25g"), ("IMBALANCE", "35g")]
    steps = [("NORMAL", "")] + imb + [(mis, "0.5mm"), (mis, "2.0mm"), ("ANOMALY_BEARING", ""), ("NORMAL", "")]
    used, out = set(), []
    for label, sev in steps:
        cands = [r for r in cat if r.label == label and (not sev or r.severity_label == sev) and r.session_id not in used]
        if not cands and sev:  # fall back to any size of that fault
            cands = [r for r in cat if r.label == label and r.session_id not in used]
        if cands:
            r = min(cands, key=lambda r: abs(r.rot_hz - rpm_hz))
            used.add(r.session_id)
            out.append(r)
    return out


class HilPlayer:
    def __init__(self, client: StreamClient, fs: float, lsb_g: float, history: int = 400):
        self.cli, self.fs, self.lsb = client, fs, lsb_g
        self.preds: deque = deque(maxlen=history)       # (prediction dict, Recording)
        self.wave: deque = deque(maxlen=int(fs * 2.5) // 48 + 4)  # chunks in g, for plotting
        self.current: Recording | None = None
        self.queue: list[Recording] = []
        self.error: str | None = None
        self.done_recordings = 0
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def play(self, recordings: list[Recording], realtime: bool = True) -> None:
        self.stop()
        self.queue = list(recordings)
        self.error = None
        self.cli.stop_flag.clear()
        self._thread = threading.Thread(target=self._run, args=(realtime,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self.busy:
            self.cli.stop_flag.set()
            self._thread.join(timeout=5)
        self.cli.stop_flag.clear()

    def _run(self, realtime: bool) -> None:
        try:
            while self.queue and not self.cli.stop_flag.is_set():
                rec = self.queue.pop(0)
                self.current = rec

                def on_pred(m, rec=rec):
                    with self._lock:
                        self.preds.append((m, rec))

                def on_sent(c):
                    self.wave.append(c.astype(np.float64) * self.lsb)

                self.cli.stream(rec.counts, rec.session_id, on_prediction=on_pred,
                                pace_hz=self.fs if realtime else None, on_sent=on_sent)
                self.done_recordings += 1
        except Exception as e:  # surfaced in the UI
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.current = None if not self.queue else self.current

    def snapshot(self) -> list[tuple[dict, Recording]]:
        with self._lock:
            return list(self.preds)
