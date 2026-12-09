# Recorded ADXL345 sessions (real hardware)

`python scripts/collect_serial.py --port COMx --label <LABEL> --duration 30 --mount m1`
writes `<LABEL>/<session_id>.csv` (standard format, acceleration in g) plus a `.json`
sidecar with the measured sample rate, gaps, clipping, FIFO overruns and device settings.

**This folder is the only irreplaceable data in the project. Back it up / commit it.**
Do not edit or relabel files by hand; record a new session instead.
