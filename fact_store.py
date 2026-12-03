"""Local quote-backed parameter inventory. Quote verification is not truth verification."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from chunking import chunks_fingerprint, tokenize

EXTRACTOR_VERSION = "parameters-v1"
# Case-sensitive SI prefixes: mW and MW must never be treated as equal.
QUANTITY = re.compile(
    r"(?<![\w.])(?P<value>[+-]?\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>Гбит/с|Мбит/с|Кбит/с|Gbit/s|Mbit/s|Kbit/s|"
    r"ГГц|МГц|кГц|Гц|GHz|MHz|kHz|Hz|кВт|мВт|Вт|kW|mW|MW|W|"
    r"кВ|мВ|В|kV|mV|V|мА|А|mA|A|ГБ|МБ|КБ|GB|MB|KB|мс|мкс|%|°C)(?!\w)"
)


def corpus_id(documents, chunks):
    payload = {"documents": documents, "chunks": chunks_fingerprint(chunks)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def extract_facts(documents, chunks):
    """Retain literal values, offsets and whole-sentence quotes, without inference."""
    docs = {doc["source"]: doc for doc in documents}
    seen = set()
    for chunk in chunks:
        doc = docs.get(chunk["source"], {})
        doc_hash = doc.get("sha256")
        if not doc_hash:
            continue
        for sentence in re.finditer(r"[^\n]+", chunk["text"]):
            quote = sentence.group(0).strip()
            if not quote or len(quote) > 4000:
                continue
            offset = sentence.start() + len(sentence.group(0)) - len(sentence.group(0).lstrip())
            for match in QUANTITY.finditer(quote):
                key = (chunk["id"], quote, match.start())
                if key in seen:
                    continue
                seen.add(key)
                identity = json.dumps([doc_hash, *key], ensure_ascii=False)
                yield {
                    "id": hashlib.sha256(identity.encode()).hexdigest(),
                    "document_id": hashlib.sha256(chunk["source"].encode()).hexdigest(),
                    "document_hash": doc_hash, "source": chunk["source"],
                    "chunk_id": chunk["id"], "page": chunk["page"],
                    "section": chunk["section"], "kind": "parameter",
                    "value": match["value"], "unit": match["unit"], "quote": quote,
                    "start": offset, "end": offset + len(quote),
                    "applicability": doc.get("technical", {}),
                    "source_version": doc_hash, "verification_status": "quote_verified",
                }


class FactStore:
    def __init__(self, path):
        self.path = Path(path)

    def replace(self, documents, chunks):
        """Publish a complete snapshot in one SQLite transaction, removing stale facts."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS facts (id TEXT PRIMARY KEY, source TEXT NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS facts_source ON facts(source)")
            db.execute("DELETE FROM facts")
            count = 0
            for fact in extract_facts(documents, chunks):
                db.execute("INSERT INTO facts VALUES (?, ?, ?)",
                           (fact["id"], fact["source"], json.dumps(fact, ensure_ascii=False)))
                count += 1
            db.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)", [
                ("corpus_id", corpus_id(documents, chunks)), ("extractor", EXTRACTOR_VERSION)])
        return count

    def search(self, question, documents, chunks, sources=None, limit=20):
        """Return candidates only for the exact loaded snapshot and allowed sources."""
        if not self.path.is_file():
            return []
        tokens = set(tokenize(question))
        if not tokens:
            return []
        by_id = {chunk["id"]: chunk for chunk in chunks}
        document_hashes = {doc["source"]: doc.get("sha256") for doc in documents}
        allowed = set(sources or ())
        try:
            with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
                metadata = dict(db.execute("SELECT key, value FROM metadata"))
                if (metadata.get("corpus_id") != corpus_id(documents, chunks)
                        or metadata.get("extractor") != EXTRACTOR_VERSION):
                    return []
                if allowed:
                    placeholders = ",".join("?" for _ in allowed)
                    rows = db.execute(f"SELECT payload FROM facts WHERE source IN ({placeholders})", sorted(allowed))
                else:
                    rows = db.execute("SELECT payload FROM facts")
                ranked = []
                for (payload,) in rows:
                    fact = json.loads(payload)
                    chunk = by_id.get(fact["chunk_id"])
                    if (not chunk or chunk["source"] != fact["source"]
                            or fact["document_hash"] != document_hashes.get(fact["source"])
                            or fact["page"] != chunk["page"]
                            or fact["section"] != chunk["section"]
                            or chunk["text"][fact["start"]:fact["end"]] != fact["quote"]
                            or (fact["value"], fact["unit"]) not in {
                                (match["value"], match["unit"]) for match in QUANTITY.finditer(fact["quote"])}
                            or fact["verification_status"] != "quote_verified"):
                        continue
                    score = len(tokens & set(tokenize(fact["quote"]))) / len(tokens)
                    if score:
                        ranked.append((score, fact))
            ranked.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
            return [{**fact, "query_coverage": score} for score, fact in ranked[:max(0, min(limit, 100))]]
        except (sqlite3.Error, ValueError, KeyError, TypeError):
            # Optional derived data must not prevent ordinary retrieval.
            return []
