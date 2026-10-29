"""Диагностика: python check.py   - проверяет, что всё готово к работе."""
import importlib
import shutil
import sys

import config

print(f"Python {sys.version.split()[0]}; профиль: {'ТЕСТ' if config.TEST else 'рабочий'}; режим поиска: {config.SEARCH_MODE}")
modules = [("pypdf", True, "чтение PDF"), ("docx", True, "чтение DOCX"),
           ("openpyxl", True, "чтение XLSX"),
           ("requests", config.USE_LLM or config.SEARCH_MODE == "hybrid", "подключение к Ollama"),
           ("numpy", config.SEARCH_MODE == "hybrid", "hybrid-поиск"),
           ("fastembed", config.RERANK_ENABLED, "локальный reranker")]
for mod, need, purpose in modules:
    try:
        importlib.import_module(mod)
        print(f"[ОК]  {mod}")
    except ImportError:
        print(f"[{'ОШИБКА' if need else 'необязательно'}] {mod} не установлен ({purpose})")
n = sum(1 for p in config.DOCS_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS) if config.DOCS_DIR.exists() else 0
print(f"Папка документов {config.DOCS_DIR.name}/: поддерживаемых файлов {n}")
print(f"Индекс: {'есть' if config.CHUNKS_FILE.exists() else 'НЕТ - запусти python ingest.py'}")
if config.RERANK_ENABLED:
    reranker_files = list(config.RERANK_CACHE_DIR.glob("models--*/snapshots/*/onnx/model_quantized.onnx"))
    print(f"Reranker: {'ОК' if reranker_files else 'НЕТ - запусти python download_reranker.py'}")
if config.OCR_ENABLED:
    print(f"OCR: tesseract={'ОК' if shutil.which('tesseract') else 'НЕТ'}, "
          f"pdftoppm={'ОК' if shutil.which('pdftoppm') else 'НЕТ'}, язык={config.OCR_LANG}")
if config.USE_LLM or config.SEARCH_MODE == "hybrid":
    from rag import check_ollama_model
    if config.USE_LLM:
        print(check_ollama_model(config.LLM_MODEL)[1])
    if config.SEARCH_MODE == "hybrid":
        print(check_ollama_model(config.EMBED_MODEL)[1])
