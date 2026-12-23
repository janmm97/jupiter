"""Per-server response cache. Access only from the FastAPI event loop."""

from collections import OrderedDict
from time import monotonic


class ResponseCache:
    def __init__(self, ttl: float, max_bytes: int = 16 * 1024 * 1024, max_entries: int = 1024):
        self.ttl = ttl
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.entries: OrderedDict[bytes, tuple[float, bytes]] = OrderedDict()
        self.size = 0

    def _remove(self, key):
        _, body = self.entries.pop(key)
        self.size -= len(body)

    def get(self, key: bytes) -> bytes | None:
        if key not in self.entries:
            return None
        expires, body = self.entries[key]
        if monotonic() >= expires:
            self._remove(key)
            return None
        self.entries.move_to_end(key)
        return body

    def put(self, key: bytes, body: bytes):
        if len(body) > self.max_bytes:
            return
        if key in self.entries:
            self._remove(key)
        while self.size + len(body) > self.max_bytes or len(self.entries) >= self.max_entries:
            self._remove(next(iter(self.entries)))
        self.entries[key] = (monotonic() + self.ttl, body)
        self.size += len(body)
