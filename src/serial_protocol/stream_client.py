"""Host side of the ESP32 STREAM mode (hardware-in-the-loop).

The laptop sends recorded vibration as ADXL345-format integer counts; the
ESP32 buffers them and runs its normal on-device pipeline (FFT features ->
INT8 multi-task model -> K-means -> health tier) exactly as for live sensor
data, then prints one JSON prediction per hop with ``stream_pos`` = index of
the window's last sample + 1.

Wire format (host -> device), one line per chunk:
    S,<n>,x,y,z,x,y,z,...*HH      HH = XOR of every char before '*'
Commands: ``STREAM BEGIN <tag>`` (resets the buffer), ``STREAM END``.

Flow control: the host never has more than (capacity - margin) samples
outstanding, where outstanding = sent - (samples the device has consumed,
derived from the last stream_pos).
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque

import numpy as np
import serial


def stream_line(counts: np.ndarray) -> bytes:
    body = "S,%d,%s" % (len(counts), ",".join(str(int(v)) for v in np.asarray(counts).reshape(-1)))
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"{body}*{cs:02X}\n".encode()


class StreamClient:
    def __init__(self, port: str, baud: int = 921600, chunk: int = 48, margin: int = 512, max_ahead: int = 3072):
        self.chunk, self.margin, self.max_ahead = chunk, margin, max_ahead
        self.last_end: dict | None = None
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, baud, 0.05
        s.dtr, s.rts = False, False  # never touch EN/IO0 (see docs: flashing)
        s.open()
        self.ser = s
        self.q: queue.Queue = queue.Queue()
        self.other: deque = deque(maxlen=200)
        self.raw: deque = deque(maxlen=64)       # (n, 3) int arrays from "R," lines (RAW ON)
        self.stop_flag = threading.Event()       # set to abort a running stream()
        self._stop = False
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()
        self.capacity, self.window, self.hop = 8192, None, None

    # ---------------------------------------------------------------- reader
    def _reader(self) -> None:
        buf = b""
        while not self._stop:
            try:
                buf += self.ser.read(65536)
            except Exception:
                break
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                line = raw.strip().decode(errors="replace")
                if line.startswith("R,") and "*" in line:
                    body, cs = line.rsplit("*", 1)
                    c = 0
                    for ch in body:
                        c ^= ord(ch)
                    if f"{c:02X}" == cs:
                        p = body.split(",")
                        try:
                            n = int(p[2])
                            self.raw.append(np.array(p[3:3 + 3 * n], dtype=np.int32).reshape(n, 3))
                        except ValueError:
                            pass
                    continue
                if line.startswith("{"):
                    try:
                        self.q.put(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    def close(self) -> None:
        self._stop = True
        time.sleep(0.1)
        try:
            self.ser.close()
        except Exception:
            pass

    def command(self, cmd: str) -> None:
        self.ser.write((cmd + "\n").encode())

    def wait_for(self, pred, timeout: float = 5.0) -> dict | None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                m = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            if pred(m):
                return m
            self.other.append(m)
        return None

    def info(self, timeout: float = 3.0, attempts: int = 3) -> dict | None:
        """INFO with retries (the board ignores input for ~1.5 s after a reset)."""
        for _ in range(attempts):
            self.command("INFO")
            m = self.wait_for(lambda m: m.get("type") == "info", timeout)
            if m:
                return m
        return None

    # ---------------------------------------------------------------- stream
    def stream(self, counts: np.ndarray, tag: str, on_prediction=None, timeout_s: float = 60.0,
               pace_hz: float | None = None, on_sent=None) -> list[dict]:
        """Send one recording (n, 3) int counts; return the device's predictions in order.

        pace_hz: if set, never send faster than this many samples/s (real-time playback for demos).
        on_sent(chunk): called with every chunk handed to the serial port (for plotting)."""
        counts = np.asarray(counts, dtype=np.int64).reshape(-1, 3)
        self.command(f"STREAM BEGIN {tag}")
        ack = self.wait_for(lambda m: m.get("type") == "stream" and m.get("event") == "begin", 5.0)
        if ack is None:
            raise TimeoutError("device did not acknowledge STREAM BEGIN (is the v2 firmware flashed?)")
        self.capacity, self.window, self.hop = int(ack["capacity"]), int(ack["window"]), int(ack["hop"])
        n = len(counts)
        expected = 0 if n < self.window else (n - self.window) // self.hop + 1
        preds: list[dict] = []
        sent, consumed = 0, 0
        t0 = t_last = time.time()
        while len(preds) < expected:
            # send while the device buffer has room
            if self.stop_flag.is_set():
                self.command("STREAM END")
                return preds
            limit = min(self.capacity - self.margin, self.max_ahead)
            while sent < n and (sent + self.chunk) - consumed <= limit:
                if pace_hz and sent >= self.window and sent + self.chunk > (time.time() - t0) * pace_hz + self.window:
                    break
                c = counts[sent:sent + self.chunk]
                self.ser.write(stream_line(c))
                if on_sent:
                    on_sent(c)
                sent += len(c)
            try:
                m = self.q.get(timeout=0.05 if sent < n else 0.5)
            except queue.Empty:
                if time.time() - t0 > timeout_s or (sent >= n and time.time() - t_last > 3.0):
                    self.command("STREAM END")
                    end = self.wait_for(lambda m: m.get("type") == "stream" and m.get("event") == "end", 2.0)
                    raise TimeoutError(f"stream {tag}: got {len(preds)}/{expected} predictions; device: {end}")
                continue
            if m.get("type") == "prediction" and m.get("source") == "esp32-stream":
                t_last = time.time()
                preds.append(m)
                consumed = int(m["stream_pos"]) - self.window + self.hop
                if on_prediction:
                    on_prediction(m)
            else:
                self.other.append(m)
        self.command("STREAM END")
        self.last_end = self.wait_for(lambda m: m.get("type") == "stream" and m.get("event") == "end", 2.0)
        if self.last_end and (self.last_end.get("overflows") or self.last_end.get("bad_lines")):
            raise RuntimeError(f"stream {tag}: device reported lost data {self.last_end}")
        return preds
