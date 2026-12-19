"""Hugging Face access without the hub client: file listing, whole-file download, and a seekable
HTTP range reader so single members can be read out of a large remote zip.

Archives are untrusted: members are only read as bytes and parsed by rasterio; nothing is
extracted to a path taken from the archive and nothing in them is executed.
"""
import io
import json
import time
from pathlib import Path

import requests

API = "https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
UA = {"User-Agent": "research-dataset-reader/0.1"}


def list_files(repo, cache=None):
    """[{path, size}] of every file in a dataset repo (cached as JSON when `cache` is given)."""
    if cache and Path(cache).exists():
        return json.loads(Path(cache).read_text())
    r = requests.get(API.format(repo=repo), headers=UA, timeout=120)
    r.raise_for_status()
    out = [dict(path=f["path"], size=int(f.get("lfs", {}).get("size", f.get("size", 0))))
           for f in r.json() if f["type"] == "file"]
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(out))
    return out


def download(repo, path, dest, expected_size=None, tries=5):
    """Download one file to dest (via dest.part); skip when dest exists with the expected size."""
    dest = Path(dest)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for k in range(tries):
        try:
            with requests.get(RESOLVE.format(repo=repo, path=path), headers=UA, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            if expected_size is not None and part.stat().st_size != expected_size:
                raise IOError(f"{path}: got {part.stat().st_size} bytes, expected {expected_size}")
            part.replace(dest)
            return dest
        except (requests.RequestException, IOError):
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP range requests.

    The signed CDN URL that /resolve/ redirects to is cached and re-resolved when it expires.
    Reads are served from a small block cache so zipfile's many small reads stay cheap."""

    def __init__(self, repo, path, size=None, block=1 << 16, session=None):
        self.repo, self.path, self.block = repo, path, block
        self.s = session or requests.Session()
        self.s.headers.update(UA)
        self.url, self.pos, self.cache = None, 0, {}
        self.size = size if size is not None else self._head()
        self.bytes_fetched = 0

    def _resolve(self):
        r = self.s.get(RESOLVE.format(repo=self.repo, path=self.path), allow_redirects=False, timeout=60)
        if r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers["Location"]
            self.url = loc if loc.startswith("http") else "https://huggingface.co" + loc
        else:
            self.url = RESOLVE.format(repo=self.repo, path=self.path)

    def _head(self):
        self._resolve()
        r = self.s.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        return int(r.headers["Content-Range"].split("/")[-1])

    def _get(self, start, end, tries=6):
        for k in range(tries):
            if self.url is None:
                self._resolve()
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                if r.status_code in (401, 403):          # signed URL expired
                    self.url = None
                    raise requests.RequestException(f"HTTP {r.status_code}")
                r.raise_for_status()
                if r.status_code != 206 and not (start == 0 and end >= self.size - 1):
                    raise requests.RequestException("server ignored the range request")
                self.bytes_fetched += len(r.content)
                return r.content
            except requests.RequestException:
                if k == tries - 1:
                    raise
                time.sleep(min(30, 2 ** k))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read_range(self, start, n):
        """n bytes at start, bypassing the block cache (for large member reads)."""
        return self._get(start, min(start + n, self.size) - 1) if n > 0 else b""

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n > 4 * self.block:                       # big read: one request, not cached
            out = self.read_range(self.pos, n)
        else:
            out = bytearray()
            p = self.pos
            while len(out) < n:
                b0 = p // self.block
                if b0 not in self.cache:
                    if len(self.cache) > 64:
                        self.cache.clear()
                    self.cache[b0] = self._get(b0 * self.block, min((b0 + 1) * self.block, self.size) - 1)
                blk = self.cache[b0]
                take = blk[p - b0 * self.block: p - b0 * self.block + n - len(out)]
                out += take
                p += len(take)
            out = bytes(out)
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)
