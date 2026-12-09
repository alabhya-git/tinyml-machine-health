import time

import numpy as np
import pytest

from src.data.recorder import SessionRecorder
from src.serial_protocol.protocol import RawBatch, checksum, encode_command, format_raw, parse_line
from src.serial_protocol.reader import SerialReader


def test_parse_prediction_json():
    m = parse_line('{"type":"prediction","final_state":"NORMAL","probabilities":[0.1,0.9]}')
    assert m["type"] == "prediction" and m["final_state"] == "NORMAL"


def test_parse_bytes_and_crlf():
    assert parse_line(b'{"type":"status","mode":"INFER"}\r\n')["mode"] == "INFER"


def test_raw_roundtrip():
    counts = np.array([[1, -2, 256], [-1024, 1023, 0]], dtype=np.int16)
    line = format_raw(100, counts)
    b = parse_line(line)
    assert isinstance(b, RawBatch) and b.seq == 100 and np.array_equal(b.counts, counts)


def test_firmware_checksum_definition():
    body = "R,5,1,1,2,3"
    assert format_raw(5, np.array([[1, 2, 3]])) == f"{body}*{checksum(body):02X}"


@pytest.mark.parametrize("bad", [
    "R,100,2,1,2,3,4,5,6*00",            # wrong checksum
    "R,100,2,1,2,3*",                    # truncated
    "R,100,3,1,2,3,4,5,6",               # no checksum
    '{"type": "prediction", "final',     # truncated JSON
    '{"no_type": 1}',                    # JSON without type
    "\x00\xff garbage \x13",
    "",
    "   ",
    "[1,2,3]",
])
def test_malformed_lines_return_none(bad):
    assert parse_line(bad) is None


def test_corrupted_raw_value_detected():
    line = format_raw(7, np.array([[10, 20, 30]]))
    corrupted = line.replace(",20,", ",21,")
    assert parse_line(corrupted) is None


def test_log_lines():
    assert parse_line("# hello")["type"] == "log"


def test_encode_command():
    assert encode_command("mode infer") == b"MODE INFER\n"
    with pytest.raises(ValueError):
        encode_command("REBOOT NOW")


# ------------------------------------------------------------------ recorder
def _batches(start, n_batches, per=8, fs=800.0):
    out, seq = [], start
    for _ in range(n_batches):
        out.append(RawBatch(seq, np.tile([[0, 0, 256]], (per, 1)).astype(np.int16)))
        seq += per
    return out


def test_recorder_timestamps_from_sync_points():
    rec = SessionRecorder("NORMAL", "t1", 800.0, 0.0039)
    true_fs = 792.0  # device oscillator 1 % slow
    for b in _batches(0, 100):
        rec.feed(b)
    for idx in (0, 200, 400, 600, 800):
        rec.feed({"type": "status", "sync_index": idx, "sync_time_us": int(5_000_000 + idx * 1e6 / true_fs)})
    df, meta = rec.finalize()
    assert meta["measured_sample_rate_hz"] == pytest.approx(true_fs, rel=1e-4)
    assert meta["timestamp_method"] == "device_sync_fit"
    assert len(df) == 800 and df["timestamp_us"].is_monotonic_increasing
    assert df["az"].iloc[0] == pytest.approx(256 * 0.0039)


def test_recorder_detects_gaps_and_duplicates():
    rec = SessionRecorder("NORMAL", "t2", 800.0, 0.0039)
    b = _batches(0, 3)
    rec.feed(b[0])
    rec.feed(b[2])  # lost batch 1 -> gap of 8
    rec.feed(b[2])  # duplicate -> ignored
    df, meta = rec.finalize()
    assert meta["gap_samples"] == 8 and meta["gap_events"] == 1
    assert meta["out_of_order_batches"] == 1 and len(df) == 16
    assert meta["timestamp_method"] == "nominal_rate_assumed"


def test_recorder_no_data_is_clear_error():
    with pytest.raises(RuntimeError, match="no samples"):
        SessionRecorder("OFF", "t3", 800.0, 0.0039).finalize()


# ------------------------------------------------------------------ reader
class FakeSerial:
    """Emulates a device that sends some lines, then 'unplugs'."""

    def __init__(self, chunks, fail_after=True):
        self.chunks = list(chunks)
        self.fail_after = fail_after
        self.written = b""

    def read(self, n):
        if self.chunks:
            return self.chunks.pop(0)
        if self.fail_after:
            raise OSError("device disconnected")
        time.sleep(0.01)
        return b""

    def write(self, data):
        self.written += data

    def close(self):
        pass


def test_reader_parses_split_lines_and_survives_disconnect():
    raw = format_raw(0, np.array([[1, 2, 3]])).encode()
    chunks = [b'{"type":"status","mo', b'de":"INFER"}\n' + raw[:5], raw[5:] + b"\n", b"junk line\n",
              b'{"type":"prediction","final_state":"OFF"}\n']
    sessions = [FakeSerial(chunks), FakeSerial([b'{"type":"info"}\n'], fail_after=False)]
    r = SerialReader("FAKE", serial_factory=lambda: sessions.pop(0), retry_s=0.05)
    r.start()
    t_end = time.time() + 3
    msgs = []
    while time.time() < t_end and len(msgs) < 4:
        msgs += r.drain()
        time.sleep(0.02)
    r.stop()
    types = [m.get("type") if isinstance(m, dict) else "raw" for m in msgs]
    assert types == ["status", "raw", "prediction", "info"]
    assert r.malformed == 1 and r.reconnects == 1


def test_reader_missing_port_does_not_crash():
    def boom():
        raise OSError("could not open port COM99")

    r = SerialReader("COM99", serial_factory=boom, reconnect=False)
    r.start()
    r.join(timeout=2)
    assert not r.connected and "could not open" in r.last_error
    assert r.send("INFO") is False
