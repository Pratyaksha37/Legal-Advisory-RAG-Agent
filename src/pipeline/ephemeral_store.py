import threading
import time
from typing import Optional

import numpy as np


class SessionData:
    def __init__(self, sid: str):
        self.sid = sid
        self.chunks: list[dict] = []
        self.vectors: Optional[np.ndarray] = None
        self.chunk_ids: list[str] = []
        self.file_names: list[str] = []
        self.last_active = time.time()
        self.created = time.time()

    def add_document(self, chunks: list[dict], vectors: np.ndarray, chunk_ids: list[str], file_name: str) -> None:
        self.chunks.extend(chunks)
        self.chunk_ids.extend(chunk_ids)
        self.file_names.append(file_name)
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        self.last_active = time.time()

    @property
    def has_data(self) -> bool:
        return self.vectors is not None and len(self.vectors) > 0

    def touch(self) -> None:
        self.last_active = time.time()


class EphemeralStore:
    def __init__(self, ttl: int = 1800):
        self._sessions: dict[str, SessionData] = {}
        self._lock = threading.Lock()
        self._ttl = ttl

    def get_or_create(self, sid: str) -> SessionData:
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = SessionData(sid)
            return self._sessions[sid]

    def get(self, sid: str) -> Optional[SessionData]:
        with self._lock:
            return self._sessions.get(sid)

    def remove(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)

    def cleanup(self) -> int:
        now = time.time()
        with self._lock:
            expired = [sid for sid, data in self._sessions.items() if now - data.last_active > self._ttl]
            for sid in expired:
                del self._sessions[sid]
        return len(expired)
