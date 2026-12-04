"""Индексация документов: python ingest.py   (python ingest.py --test - тестовый набор)
Читает всё из папки docs/, режет на фрагменты и строит индекс заново."""
import json
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path

import config
from chunking import chunks_fingerprint, make_chunks

EXTS = set(config.ALLOWED_EXTENSIONS)
INGEST_PIPELINE_VERSION = 2

_VENDOR_NAMES = ("Cisco", "Huawei", "Juniper", "MikroTik", "Zyxel", "Eltex",
                 "D-Link", "Aruba", "Fortinet", "HPE", "Nokia")
_VERSION_RE = re.compile(
    r"\b(?:version|версия|release|релиз|firmware|прошивка|ios(?:\s+xe)?|nx-os)"
    r"\s*[:№#v-]*\s*([a-z]?\d+(?:\.\d+){1,4}(?:\([a-z0-9.]+\))?)",
    re.I,
)
_MODEL_RE = re.compile(
    r"\b(?:model|модель|platform|платформа)\s*[:№#-]*\s*"
    r"([A-ZА-Я0-9][A-ZА-Я0-9._/-]{2,31})",
    re.I,
)


def extract_technical_metadata(source, pages):
    """Извлекает только явно подписанные модель/версию, не пытаясь угадывать их."""
    text = f"{source}\n" + "\n".join(value for _, value in pages)[:60000]
    lowered = text.lower()
    vendors = [name for name in _VENDOR_NAMES if name.lower() in lowered]
    versions = list(dict.fromkeys(
        match.group(1).rstrip(".,;:") for match in _VERSION_RE.finditer(text)))[:12]
    models = list(dict.fromkeys(
        match.group(1).rstrip(".,;:") for match in _MODEL_RE.finditer(text)))[:12]
    from symbolic_verifier import temporal_metadata
    return {"vendors": vendors, "models": models, "versions": versions, **temporal_metadata(text)}


def read_pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        if config.OCR_ENABLED and len(text.strip()) < 50:
            ocr_text = _ocr_pdf_page(path, i)
            if len(ocr_text.strip()) > len(text.strip()):
                text = ocr_text
        pages.append((i, text))
    return pages


def _ocr_image(path):
    exe = shutil.which("tesseract")
    if not exe:
        return ""
    try:
        result = subprocess.run(
            [exe, str(path), "stdout", "-l", config.OCR_LANG],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=config.OCR_TIMEOUT, check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def _ocr_pdf_page(path, page_number):
    renderer = shutil.which("pdftoppm")
    if not renderer or not shutil.which("tesseract"):
        return ""
    with tempfile.TemporaryDirectory(prefix="rag-ocr-") as td:
        prefix = Path(td) / "page"
        try:
            result = subprocess.run(
                [renderer, "-f", str(page_number), "-l", str(page_number), "-singlefile",
                 "-r", str(config.OCR_DPI), "-png", str(path), str(prefix)],
                capture_output=True, timeout=config.OCR_TIMEOUT, check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return ""
        image = prefix.with_suffix(".png")
        return _ocr_image(image) if result.returncode == 0 and image.exists() else ""


def read_docx(path):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    lines = []
    # python-docx хранит paragraphs/tables в отдельных списках. Обходим XML,
    # чтобы не разрушать исходный порядок инструкций и относящихся к ним таблиц.
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "").lower() if p.style else ""
            if style.startswith("heading") or style.startswith("заголовок"):
                level = next((x for x in style.split() if x.isdigit()), "2")
                text = "#" * min(int(level), 6) + " " + text
            lines.append(text)
        elif child.tag.endswith("}tbl"):
            table = Table(child, doc)
            rows = [[" ".join(c.text.split()) for c in row.cells] for row in table.rows]
            if rows:
                lines.append(" | ".join(rows[0]))
                lines.append(" | ".join("---" for _ in rows[0]))
                lines.extend(" | ".join(row) for row in rows[1:])
    return [(1, "\n".join(lines))]


def read_xlsx(path):
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise RuntimeError("Для XLSX установи пакет openpyxl") from e
    book = load_workbook(path, read_only=True, data_only=True)
    pages = []
    try:
        for i, sheet in enumerate(book.worksheets, 1):
            lines = [f"# Лист: {sheet.title}"]
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                while values and not values[-1]:
                    values.pop()
                if any(values):
                    lines.append(" | ".join(values))
            pages.append((i, "\n".join(lines)))
    finally:
        book.close()
    return pages


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def _decode_bytes(raw):
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="ignore")


def read_txt(path):
    return [(1, _decode_bytes(path.read_bytes()))]


def read_html(path):
    parser = _HTMLText()
    parser.feed(_decode_bytes(path.read_bytes()))
    return [(1, "".join(parser.parts))]


def read_any(path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".xlsx":
        return read_xlsx(path)
    if ext in {".html", ".htm"}:
        return read_html(path)
    if ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        return [(1, _ocr_image(path))]
    return read_txt(path)


def build_vectors(chunks):
    """Считает dense embeddings через локальную Ollama и сохраняет NumPy-матрицу."""
    try:
        import numpy as np
        import requests
    except ImportError as e:
        raise RuntimeError(f"Для hybrid-режима нужны numpy и requests ({e})") from e
    texts = [(f"{c['section']}\n{c['text']}" if c["section"] and c["section"] not in c["text"][:200]
              else c["text"]) for c in chunks]
    from local_transport import local_session
    from embedding_cache import embed_texts
    with local_session() as session:
        vectors, cache_info = embed_texts(
            texts, session, config.INDEX_DIR / "embedding-cache.sqlite3", config)
    print(f"Embeddings: переиспользовано {cache_info['reused']}, вычислено {cache_info['computed']}.")
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
        raise RuntimeError("Некорректная матрица embeddings")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=config.INDEX_DIR,
                                     prefix="vectors-", suffix=".tmp", delete=False) as f:
        np.save(f, matrix, allow_pickle=False)
        vector_temp = f.name
    meta = {"schema": 1, "model": config.EMBED_MODEL, "count": len(chunks),
            "model_digest": cache_info["model_digest"],
            "dimension": int(matrix.shape[1]), "fingerprint": chunks_fingerprint(chunks)}
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=config.INDEX_DIR,
                                     prefix="vectors-meta-", suffix=".tmp", delete=False) as f:
        json.dump(meta, f, ensure_ascii=False)
        meta_temp = f.name
    os.replace(vector_temp, config.VECTORS_FILE)
    os.replace(meta_temp, config.VECTOR_META_FILE)
    print(f"Векторный индекс: {matrix.shape[0]} × {matrix.shape[1]}.")


def _file_meta(path, rel):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    stat = path.stat()
    return {"source": rel, "sha256": h.hexdigest(), "size": stat.st_size,
            "mtime": int(stat.st_mtime)}


def _ingest_signature():
    return {
        "pipeline_version": INGEST_PIPELINE_VERSION,
        "chunk_max_chars": config.CHUNK_MAX_CHARS,
        "chunk_min_chars": config.CHUNK_MIN_CHARS,
        "chunk_overlap_chars": config.CHUNK_OVERLAP_CHARS,
        "ocr_enabled": config.OCR_ENABLED,
        "ocr_lang": config.OCR_LANG,
        "ocr_dpi": config.OCR_DPI,
        "pdf_layout": config.PDF_LAYOUT_ENABLED,
        "pdf_layout_backend": importlib.util.find_spec("fitz") is not None,
    }


def build_index(progress=print):
    """Строит индекс и возвращает сводку. Подходит для CLI и веб-интерфейса."""
    files = sorted(p for p in config.DOCS_DIR.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        raise RuntimeError(f"В папке {config.DOCS_DIR} нет поддерживаемых документов")

    chunks, skipped, documents = [], [], []
    previous_by_source = {}
    signature = _ingest_signature()
    previous_signature = None
    try:
        previous = json.loads(config.CHUNKS_FILE.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            raise ValueError("Некорректный прежний индекс")
        previous_signature = previous.get("ingest_signature")
        for document in previous.get("documents", []):
            if isinstance(document, dict) and isinstance(document.get("source"), str):
                previous_by_source[document["source"]] = document
        previous_chunks = previous.get("chunks", [])
        if not isinstance(previous_chunks, list):
            previous_chunks = []
    except (OSError, ValueError, TypeError):
        previous_chunks = []
    chunks_by_source = {}
    for chunk in previous_chunks:
        if isinstance(chunk, dict) and isinstance(chunk.get("source"), str):
            chunks_by_source.setdefault(chunk["source"], []).append(chunk)

    for path in files:
        rel = str(path.relative_to(config.DOCS_DIR)).replace("\\", "/")
        current_meta = _file_meta(path, rel)
        old_meta = previous_by_source.get(rel, {})
        old_chunks = chunks_by_source.get(rel, [])
        reusable_chunks = bool(old_chunks) and all(
            chunk.get("source") == rel and isinstance(chunk.get("id"), str)
            and isinstance(chunk.get("text"), str) and isinstance(chunk.get("section"), str)
            and isinstance(chunk.get("page"), int) and not isinstance(chunk.get("page"), bool)
            and isinstance(chunk.get("section_path", []), list)
            for chunk in old_chunks
        )
        if (previous_signature == signature
                and old_meta.get("sha256") == current_meta["sha256"] and reusable_chunks):
            chunks.extend(old_chunks)
            meta = {**old_meta, **current_meta,
                    "pages": old_meta.get("pages", 0), "chunks": len(old_chunks),
                    "technical": old_meta.get("technical", {})}
            documents.append(meta)
            progress(f"[БЕЗ ИЗМЕНЕНИЙ] {rel}: переиспользовано {len(old_chunks)} фрагментов")
            continue
        try:
            pages = read_any(path)
        except Exception as e:
            progress(f"[ПРОПУЩЕН] {rel}: не удалось прочитать ({e})")
            skipped.append({"source": rel, "reason": str(e)})
            continue
        technical = extract_technical_metadata(rel, pages)
        if sum(len(t.strip()) for _, t in pages) < 50:
            reason = ("текст не распознан: документ пуст, качество скана недостаточно "
                      "или OCR недоступен")
            progress(f"[ПРОПУЩЕН] {rel}: {reason}")
            skipped.append({"source": rel, "reason": reason})
            continue
        parts = make_chunks(pages, config.CHUNK_MAX_CHARS, config.CHUNK_MIN_CHARS,
                            config.CHUNK_OVERLAP_CHARS)
        for i, ch in enumerate(parts):
            chunks.append({"id": f"{rel}::{i}", "source": rel, "page": int(ch["page"]),
                           "section": ch["section"],
                           "section_path": ch.get("section_path", [ch["section"]] if ch["section"] else []),
                           "text": ch["text"]})
        meta = current_meta
        meta.update({"pages": len(pages), "chunks": len(parts), "technical": technical})
        if path.suffix.lower() == ".pdf" and config.PDF_LAYOUT_ENABLED:
            try:
                from pdf_layout import collect_layout
                meta["pdf_layout"] = collect_layout(path, config.INDEX_DIR / "assets", current_meta["sha256"])
            except Exception as error:
                meta["pdf_layout"] = {"backend": "failed", "error": str(error), "blocks": [], "assets": [], "pages": []}
        documents.append(meta)
        progress(f"[OK] {rel}: {len(pages)} стр., {len(parts)} фрагментов")

    if not chunks:
        raise RuntimeError("Нечего индексировать: ни один документ не удалось прочитать")

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    data = {"schema": 3, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": config.SEARCH_MODE, "ingest_signature": signature,
            "documents": documents, "skipped": skipped, "chunks": chunks}
    # Атомарная замена: работающий поиск никогда не увидит наполовину записанный JSON.
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=config.INDEX_DIR,
                                     prefix="chunks-", suffix=".tmp", delete=False) as f:
        json.dump(data, f, ensure_ascii=False)
        temp_name = f.name
    n_docs = len({c["source"] for c in chunks})
    progress(f"Готово: {len(chunks)} фрагментов из {n_docs} документов -> {config.CHUNKS_FILE}")
    if skipped:
        progress(f"Пропущено файлов: {len(skipped)}")

    if config.SEARCH_MODE == "hybrid":
        try:
            build_vectors(chunks)
        except Exception:
            Path(temp_name).unlink(missing_ok=True)
            raise
    os.replace(temp_name, config.CHUNKS_FILE)
    from fact_store import FactStore
    fact_count = FactStore(config.CHUNKS_FILE.parent / "facts.sqlite3").replace(documents, chunks)
    return {"documents": n_docs, "chunks": len(chunks), "skipped": skipped,
            "built": data["built"], "facts": fact_count}


def main():
    try:
        build_index()
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
