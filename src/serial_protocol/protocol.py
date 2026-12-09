"""ESP32 <-> laptop line protocol (newline-delimited, see docs/serial_protocol.md).

Device -> laptop
  {"type": "...", ...}          JSON telemetry: info | status | prediction | ack |
                                error | diag | diag_sample | selftest | selftest_vector
  R,<seq>,<n>,x,y,z,...*HH      raw ADXL345 counts for samples seq..seq+n-1,
                                HH = XOR of all characters before '*' (hex)
  # free text                   human-readable log line
Laptop -> device
  MODE INFER|COLLECT|DIAG|REPLAY|IDLE, SELFTEST, RAW ON|OFF, INFO, STATUS, REINIT, HELP

The parser never raises on bad input: malformed lines return None and are
counted by the reader, so a noisy cable or a reset mid-line cannot crash the
dashboard or the data collector.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

COMMANDS = ("MODE INFER", "MODE COLLECT", "MODE DIAG", "MODE REPLAY", "MODE IDLE", "SELFTEST",
            "RAW ON", "RAW OFF", "INFO", "STATUS", "REINIT", "HELP", "PINTEST", "PINSCAN",
            "LED GREEN", "LED RED", "LED OFF", "LED AUTO")


@dataclass
class RawBatch:
    seq: int
    counts: np.ndarray  # (n, 3) int16

    @property
    def n(self) -> int:
        return int(self.counts.shape[0])


def checksum(payload: str) -> int:
    cs = 0
    for ch in payload.encode("ascii", errors="replace"):
        cs ^= ch
    return cs


def format_raw(seq: int, counts: np.ndarray) -> str:
    """Encode exactly like the firmware (used by tests and the device emulator)."""
    flat = np.asarray(counts, dtype=np.int64).reshape(-1)
    body = f"R,{seq},{len(flat) // 3}" + "".join(f",{v}" for v in flat)
    return f"{body}*{checksum(body):02X}"


def parse_raw(line: str) -> RawBatch | None:
    star = line.rfind("*")
    if star < 0 or len(line) - star != 3:
        return None
    body, cs_txt = line[:star], line[star + 1:]
    try:
        if int(cs_txt, 16) != checksum(body):
            return None
        parts = body.split(",")
        seq, n = int(parts[1]), int(parts[2])
        vals = [int(v) for v in parts[3:]]
    except (ValueError, IndexError):
        return None
    if n <= 0 or len(vals) != 3 * n or seq < 0:
        return None
    arr = np.asarray(vals, dtype=np.int64).reshape(n, 3)
    if np.any(np.abs(arr) > 32768):
        return None
    return RawBatch(seq=seq, counts=arr.astype(np.int16))


def parse_line(line: str | bytes):
    """Return dict (JSON/log message), RawBatch, or None for junk."""
    if isinstance(line, (bytes, bytearray)):
        line = line.decode("utf-8", errors="replace")
    line = line.strip().lstrip("\x00")
    if not line:
        return None
    if line.startswith("{"):
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(obj, dict) or "type" not in obj:
            return None
        return obj
    if line.startswith("R,"):
        return parse_raw(line)
    if line.startswith("#"):
        return {"type": "log", "msg": line[1:].strip()}
    return None


def encode_command(cmd: str) -> bytes:
    cmd = cmd.strip().upper()
    if cmd not in COMMANDS:
        raise ValueError(f"unknown command {cmd!r}; valid: {COMMANDS}")
    return (cmd + "\n").encode("ascii")
