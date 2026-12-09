"""Hardware-in-the-loop wire format + MaFaulDa loader."""
import numpy as np
import pytest

from src.config import DATA_DIR, DspParams, load_config, map_label
from src.serial_protocol.stream_client import stream_line


def test_stream_line_format_and_checksum():
    counts = np.array([[1, -2, 3], [400, -4095, 4095]])
    line = stream_line(counts).decode()
    assert line.endswith("\n") and line.startswith("S,2,1,-2,3,400,-4095,4095*")
    body, cs = line.strip().rsplit("*", 1)
    x = 0
    for ch in body:
        x ^= ord(ch)
    assert f"{x:02X}" == cs  # same XOR rule as firmware parse_stream_line()


def test_stream_line_fits_firmware_line_buffer():
    from pathlib import Path
    import re

    cfg_h = (Path(__file__).resolve().parents[1] / "firmware" / "include" / "app_config.h").read_text()
    line_max = int(re.search(r"#define SERIAL_LINE_MAX (\d+)", cfg_h).group(1))
    worst = np.full((48, 3), -4095)  # default chunk = 48 samples, widest numbers
    assert len(stream_line(worst)) < line_max


def test_label_maps():
    cfg = load_config()
    assert map_label("MISALIGN_H", cfg, "machine") == "MISALIGNMENT"
    assert map_label("MISALIGN_V", cfg, "machine4") == "MISALIGN_V"
    assert map_label("IMBALANCE", cfg, "machine") == "IMBALANCE"


def test_mafaulda_loader_quantises_like_adxl345():
    root = DATA_DIR / "external" / "mafaulda"
    if not (root / "manifest.csv").exists():
        pytest.skip("MaFaulDa not downloaded")
    from src.data.mafaulda import load_mafaulda_sessions

    p = DspParams.from_config(load_config())
    s = load_mafaulda_sessions(root, p.sample_rate_hz, p.lsb_g, p.max_counts, subsets=("imbalance",))[0]
    counts = s.data / p.lsb_g
    assert np.allclose(counts, np.rint(counts))           # exactly on the ADXL345 grid
    assert np.abs(counts).max() <= p.max_counts + 1
    assert 0 < s.meta["severity"] <= 1 and s.meta["rot_hz"] > 5
    assert s.measured_rate_hz == pytest.approx(p.sample_rate_hz, rel=1e-3)
