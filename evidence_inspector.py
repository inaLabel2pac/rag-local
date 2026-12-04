"""Resolve an indexed quote to a hash-checked local original, never to generated media."""
from pathlib import Path
from urllib.parse import quote

from check_offline import sha256_file


def inspect_evidence(searcher, chunk_id, docs_dir):
    position = searcher.pos.get(chunk_id)
    if position is None:
        raise ValueError("Фрагмент отсутствует в текущем индексе")
    chunk = searcher.chunks[position]
    root = Path(docs_dir).resolve()
    original = (root / chunk["source"]).resolve()
    if root not in original.parents:
        raise ValueError("Недопустимый путь оригинала")
    document = next((doc for doc in searcher.documents if doc.get("source") == chunk["source"]), {})
    expected_hash = document.get("sha256")
    original_matches = bool(expected_hash and original.is_file()
                            and sha256_file(original) == expected_hash)
    suffix = original.suffix.lower()
    layout = document.get("pdf_layout", {})
    normalized_quote = " ".join(chunk["text"].split())
    regions = [block for block in layout.get("blocks", [])
               if block.get("page") == chunk.get("page") and len(block.get("text", "")) >= 8 and
               (" ".join(block["text"].split()) in normalized_quote or
                normalized_quote in " ".join(block["text"].split()))]
    if original_matches and suffix == ".pdf":
        try:
            from pdf_layout import quote_regions
            regions = quote_regions(original, chunk.get("page", 1), chunk["text"]) or regions
        except Exception:
            pass  # Keep explicitly qualified extraction-time coordinates.
    kind = "pdf" if suffix == ".pdf" else "image" if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} else "text"
    return {"chunk_id": chunk_id, "source": chunk["source"], "page": chunk.get("page", 0),
            "section": chunk.get("section", ""), "quote": chunk["text"],
            "document_hash": expected_hash, "original_matches_index": original_matches,
            "kind": kind, "technical": document.get("technical", {}),
            "original_url": "/doc/" + quote(chunk["source"], safe="") + "?sha256=" + expected_hash if original_matches else None,
            "coordinates": regions or None,
            "page_geometry": next((page for page in layout.get("pages", []) if page.get("page") == chunk.get("page")), None),
            "assets": [asset for asset in layout.get("assets", []) if asset.get("page") == chunk.get("page")],
            "verification": "exact_index_quote; original_hash_matched" if original_matches else
                            "original_missing_changed_or_unversioned"}
