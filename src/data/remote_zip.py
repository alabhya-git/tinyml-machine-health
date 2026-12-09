"""Read members of a remote zip archive with HTTP range requests (no full download)."""
from __future__ import annotations

import io
import zipfile

import requests


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests (block cache)."""

    BLOCK = 1 << 18

    def __init__(self, url: str, session: requests.Session):
        self.url, self.s, self.pos, self.cache = url, session, 0, {}
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            a = i * self.BLOCK
            b = min(a + self.BLOCK, self.size) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            r.raise_for_status()
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[i] = r.content
        return self.cache[i]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            i, o = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_remote_zip(url: str, user_agent: str = "tinyml-course-project-fetch/1.0") -> zipfile.ZipFile:
    s = requests.Session()
    s.headers["User-Agent"] = user_agent
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, s), buffer_size=1 << 16))
