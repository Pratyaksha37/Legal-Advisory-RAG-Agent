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
        self.history: list[dict[str, str]] = []
        self.created = time.time()
        self.last_active = self.created
        self._upload_seq: int = 0

    def add_document(self, chunks: list[dict], vectors: np.ndarray, chunk_ids: list[str], file_name: str) -> None:
        self._upload_seq += 1
        for chunk in chunks:
            meta = dict(chunk.get("metadata") or {})
            meta["_upload_seq"] = self._upload_seq
            meta["_doc_name"] = file_name
            chunk["metadata"] = meta
        self.chunks.extend(chunks)
        self.chunk_ids.extend(chunk_ids)
        self.file_names.append(file_name)
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        self.last_active = time.time()

    def add_turn(self, user_query: str, assistant_answer: str, max_turns: int = 10) -> None:
        self.history.append({"role": "user", "content": user_query})
        self.history.append({"role": "assistant", "content": assistant_answer})
        max_messages = max_turns * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]
        self.last_active = time.time()

    def get_recent_history(self, max_turns: int = 6) -> list[dict[str, str]]:
        return list(self.history[-(max_turns * 2) :])

    @property
    def has_data(self) -> bool:
        return self.vectors is not None and len(self.vectors) > 0

    def is_expired(self, ttl: int) -> bool:
        return (time.time() - self.last_active) > ttl

    def touch(self) -> None:
        self.last_active = time.time()

    def clear(self) -> None:
        self.chunks.clear()
        self.vectors = None
        self.chunk_ids.clear()
        self.file_names.clear()
        self.history.clear()


class EphemeralStore:
    def __init__(self, ttl: int = 1800):
        self._sessions: dict[str, SessionData] = {}
        self._lock = threading.Lock()
        self._ttl = ttl

    def get_or_create(self, sid: str) -> SessionData:
        with self._lock:
            existing = self._sessions.get(sid)
            if existing is not None and existing.is_expired(self._ttl):
                existing.clear()
                del self._sessions[sid]
                existing = None
            if existing is None:
                existing = SessionData(sid)
                self._sessions[sid] = existing
            return existing

    def get(self, sid: str) -> Optional[SessionData]:
        with self._lock:
            data = self._sessions.get(sid)
            if data is None:
                return None
            if data.is_expired(self._ttl):
                data.clear()
                del self._sessions[sid]
                return None
            return data

    def remove(self, sid: str) -> bool:
        with self._lock:
            data = self._sessions.pop(sid, None)
            if data is not None:
                data.clear()
                return True
            return False

    def cleanup(self) -> int:
        with self._lock:
            expired = [sid for sid, data in self._sessions.items() if data.is_expired(self._ttl)]
            for sid in expired:
                self._sessions[sid].clear()
                del self._sessions[sid]
        return len(expired)
