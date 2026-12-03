"""Incremental embeddings keyed by actual installed model digest and exact input text."""
import hashlib
import json
import sqlite3
from contextlib import closing


def _key(model, digest, text):
    return hashlib.sha256(json.dumps([model, digest, text], ensure_ascii=False).encode()).hexdigest()


def embed_texts(texts, session, cache_path, config):
    import numpy as np
    import requests

    digest = None
    try:
        response = session.get(f"{config.OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            for entry in response.json().get("models", []):
                if entry.get("name") in {config.EMBED_MODEL, config.EMBED_MODEL + ":latest"}:
                    value = entry.get("digest")
                    if isinstance(value, str) and value:
                        digest = value
                        break
    except (requests.RequestException, ValueError, TypeError):
        pass  # Without a verified model identity, recompute instead of trusting cache.

    vectors = [None] * len(texts)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache_path, timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT NOT NULL)")
        keys = [_key(config.EMBED_MODEL, digest, text) for text in texts]

        def valid(vector):
            try:
                array = np.asarray(vector, dtype=np.float32)
                return array.ndim == 1 and array.size > 0 and np.isfinite(array).all() and np.linalg.norm(array) > 0
            except (TypeError, ValueError):
                return False

        if digest:
            for index, key in enumerate(keys):
                row = db.execute("SELECT vector FROM embeddings WHERE key = ?", (key,)).fetchone()
                if row:
                    try:
                        candidate = json.loads(row[0])
                        if valid(candidate):
                            vectors[index] = candidate
                    except (ValueError, TypeError):
                        pass
        missing = [index for index, value in enumerate(vectors) if value is None]
        for start in range(0, len(missing), config.EMBED_BATCH_SIZE):
            indices = missing[start:start + config.EMBED_BATCH_SIZE]
            options = ({"num_gpu": config.EMBED_INDEX_NUM_GPU}
                       if config.EMBED_INDEX_NUM_GPU is not None else {})
            try:
                response = session.post(
                    f"{config.OLLAMA_URL}/api/embed",
                    json={"model": config.EMBED_MODEL, "input": [texts[i] for i in indices],
                          "truncate": True, "options": options,
                          "keep_alive": 0 if start + len(indices) >= len(missing) else config.EMBED_INDEX_KEEP_ALIVE},
                    timeout=config.EMBED_TIMEOUT)
            except requests.RequestException as error:
                raise RuntimeError(f"Ошибка локального embedding backend: {error}") from error
            if response.status_code != 200:
                raise RuntimeError(f"Ошибка embeddings Ollama {response.status_code}: {response.text[:300]}")
            part = response.json().get("embeddings", [])
            if len(part) != len(indices) or any(not valid(vector) for vector in part):
                raise RuntimeError("Ollama вернула некорректные embeddings")
            for index, vector in zip(indices, part):
                vectors[index] = vector
                if digest:
                    db.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                               (keys[index], json.dumps(vector, allow_nan=False)))
        if len({len(vector) for vector in vectors}) != 1:
            raise RuntimeError("Несовместимые размерности embeddings; очистите embedding-cache.sqlite3")
        if digest:
            # Bound persistent cache to this indexed corpus/model, not all past edits.
            db.execute("CREATE TEMP TABLE active_keys (key TEXT PRIMARY KEY)")
            db.executemany("INSERT OR IGNORE INTO active_keys VALUES (?)", ((key,) for key in keys))
            db.execute("DELETE FROM embeddings WHERE key NOT IN (SELECT key FROM active_keys)")
    return vectors, {"reused": len(texts) - len(missing), "computed": len(missing), "model_digest": digest}
