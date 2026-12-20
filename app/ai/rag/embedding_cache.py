"""임베딩 결과를 디스크에 저장해 같은 텍스트를 다시 부르지 않는다.

평가는 설정을 바꿔 가며 같은 문서를 여러 번 색인한다. 청킹이 같은 청크와 같은 질문은 임베딩도 같으므로
캐시가 있으면 두 번째부터는 API 호출이 없고(비용 0), 결과도 항상 같다.
키는 `모델 ID + 텍스트`의 해시다. 모델이나 차원이 바뀌면 다른 키가 되어 섞이지 않는다.
"""

import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.ai.rag.embedding import Embedder


class CachedEmbedder:
    """다른 Embedder를 감싸 SQLite 파일에 결과를 남긴다. 벡터는 float64 그대로 저장해 첫 호출과 이후가 정확히 같다."""

    def __init__(self, inner: Embedder, path: str | Path) -> None:
        self._inner = inner
        self.dimension = inner.dimension
        self.model_id = inner.model_id
        self.hits = 0  # 이번 실행에서 캐시로 해결한 텍스트 수
        self.misses = 0  # 실제로 inner를 불러 임베딩한 텍스트 수(비용이 드는 쪽)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")

    def close(self) -> None:
        self._db.close()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_id}\0{text}".encode()).hexdigest()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension))
        keys = [self._key(t) for t in texts]
        found = self._lookup(set(keys))
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in found))  # 중복 제거, 순서 유지
        if missing:
            fresh = np.asarray(self._inner.embed(missing), dtype=float)
            if fresh.shape != (len(missing), self.dimension):
                raise ValueError(f"embedder returned shape {fresh.shape}, expected {(len(missing), self.dimension)}")
            with self._db:
                self._db.executemany(
                    "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                    [(self._key(t), v.tobytes()) for t, v in zip(missing, fresh)],
                )
            found.update({self._key(t): v for t, v in zip(missing, fresh)})
        self.misses += len(missing)
        self.hits += len(texts) - len(missing)
        return np.vstack([found[k] for k in keys])

    def _lookup(self, keys: set[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        wanted = list(keys)
        for i in range(0, len(wanted), 500):  # SQLite 변수 개수 제한을 피한다
            chunk = wanted[i:i + 500]
            rows = self._db.execute(
                f"SELECT key, vector FROM embeddings WHERE key IN ({','.join('?' * len(chunk))})", chunk,
            ).fetchall()
            found.update({k: np.frombuffer(blob, dtype=float) for k, blob in rows})
        return found
