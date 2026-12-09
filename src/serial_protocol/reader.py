"""Background serial reader with automatic reconnect (pyserial)."""
from __future__ import annotations

import queue
import threading
import time

from src.serial_protocol.protocol import encode_command, parse_line


def list_ports() -> list[tuple[str, str]]:
    try:
        from serial.tools import list_ports as lp
    except ImportError:  # pragma: no cover
        return []
    return [(p.device, p.description or "") for p in sorted(lp.comports(), key=lambda p: p.device)]


class SerialReader(threading.Thread):
    """Reads lines, parses them, and pushes messages into a bounded queue.

    Survives cable unplug / board reset: on any serial error it closes the port
    and retries every ``retry_s`` seconds while ``reconnect`` is True.
    """

    def __init__(self, port: str, baud: int = 921600, reconnect: bool = True, retry_s: float = 1.0,
                 max_queue: int = 50000, serial_factory=None):
        super().__init__(daemon=True, name=f"serial-{port}")
        self.port, self.baud = port, baud
        self.reconnect, self.retry_s = reconnect, retry_s
        self.messages: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._ser = None
        self._lock = threading.Lock()
        self._factory = serial_factory
        self.connected = False
        self.last_error = ""
        self.lines = 0
        self.malformed = 0
        self.dropped_messages = 0
        self.reconnects = 0
        self.last_rx = 0.0

    # -------------------------------------------------------------- control
    def _open(self):
        if self._factory is not None:
            return self._factory()
        import serial

        # Configure DTR/RTS *before* opening: on boards whose USB-UART bridge drives
        # EN (reset) from RTS - like the 7Semi ESP32-S3 - pyserial's default
        # (lines asserted on open) would reset the ESP32 and hold it in reset.
        s = serial.Serial()
        s.port, s.baudrate, s.timeout, s.write_timeout = self.port, self.baud, 0.2, 1.0
        s.dtr = False
        s.rts = False
        s.open()
        s.reset_input_buffer()
        return s

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass

    def send(self, cmd: str) -> bool:
        data = encode_command(cmd)
        with self._lock:
            if self._ser is None or not self.connected:
                return False
            try:
                self._ser.write(data)
                return True
            except Exception as e:  # pragma: no cover - hardware dependent
                self.last_error = str(e)
                return False

    def drain(self, max_items: int = 100000) -> list:
        out = []
        try:
            while len(out) < max_items:
                out.append(self.messages.get_nowait())
        except queue.Empty:
            pass
        return out

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        buf = b""
        while not self._stop.is_set():
            if self._ser is None:
                try:
                    ser = self._open()
                    with self._lock:
                        self._ser = ser
                    self.connected = True
                    self.last_error = ""
                    buf = b""
                except Exception as e:
                    self.connected = False
                    self.last_error = f"open failed: {e}"
                    if not self.reconnect:
                        return
                    time.sleep(self.retry_s)
                    continue
            try:
                chunk = self._ser.read(4096)
            except Exception as e:
                self.connected = False
                self.last_error = f"read failed: {e}"
                with self._lock:
                    try:
                        self._ser.close()
                    except Exception:
                        pass
                    self._ser = None
                if not self.reconnect or self._stop.is_set():
                    return
                self.reconnects += 1
                time.sleep(self.retry_s)
                continue
            if not chunk:
                continue
            self.last_rx = time.time()
            buf += chunk
            if len(buf) > 1_000_000:  # no newline for 1 MB: garbage, resync
                buf = b""
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                self.lines += 1
                msg = parse_line(raw)
                if msg is None:
                    if raw.strip():
                        self.malformed += 1
                    continue
                try:
                    self.messages.put_nowait(msg)
                except queue.Full:
                    try:
                        self.messages.get_nowait()
                    except queue.Empty:
                        pass
                    self.dropped_messages += 1
                    self.messages.put_nowait(msg)
        self.connected = False
