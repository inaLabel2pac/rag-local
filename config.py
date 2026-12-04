"""Настройки системы. Меняй только этот файл."""
import os
import sys
from functools import lru_cache
from pathlib import Path

# Консоль Windows: выводить русский текст без ошибок кодировки
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Работаем офлайн: никаких обращений к интернету и телеметрии
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Ключ --test включает тестовый набор (папка docs_test, вымышленные документы)
TEST = "--test" in sys.argv or os.environ.get("RAG_PROFILE") == "test"
while "--test" in sys.argv:
    sys.argv.remove("--test")

BASE = Path(__file__).resolve().parent
_SUF = "_test" if TEST else ""
DOCS_DIR = BASE / ("docs" + _SUF)        # локальные исходные документы
INDEX_DIR = BASE / ("index" + _SUF)      # здесь хранится индекс
CHUNKS_FILE = INDEX_DIR / "chunks.json"  # все фрагменты текста с источниками
VECTORS_FILE = INDEX_DIR / "vectors.npy"  # dense-векторы (только режим hybrid)
VECTOR_META_FILE = INDEX_DIR / "vectors.json"

# ---------------- Этап 1: поиск ----------------
# "bm25"   - поиск по словам. Нейросети не нужны, работает на любом ПК.
# "hybrid" - BM25 + embeddings через локальную Ollama, объединение результатов по RRF.
SEARCH_MODE = "hybrid"
BM25_FALLBACK_ENABLED = True
VERIFIED_ANSWER_CACHE_SIZE = 128

CHUNK_MAX_CHARS = 1200   # максимальный размер фрагмента
CHUNK_MIN_CHARS = 200    # слишком короткие фрагменты склеиваются
CHUNK_OVERLAP_CHARS = 160  # перекрытие соседних фрагментов, чтобы не терять контекст
CANDIDATES = 20          # сколько кандидатов берём из каждого поиска
TOP_K = 5                # сколько фрагментов показываем / отдаём модели
CONTEXT_MAX_CHUNKS = 8   # с соседними фрагментами для законченного смыслового блока
CONTEXT_NEIGHBOR_RADIUS = 1
MIN_BM25_SCORE = 0.35    # защита от выдачи случайного совпадения
STRONG_BM25_SCORE = 3.0  # точное сильное совпадение может пройти semantic gate
MIN_QUERY_COVERAGE = 0.20  # доля значимых слов вопроса, найденных во фрагменте
MIN_VECTOR_SCORE = 0.28  # калибруется на questions.csv для выбранной embedding-модели

# Для сложных вопросов поиск сначала выбирает разделы, затем собирает фрагменты
# по нескольким аспектам запроса (условия, шаги, команды, проверка, ограничения).
HIERARCHICAL_RETRIEVAL = True
HIERARCHICAL_SECTION_LIMIT = 8
HIERARCHICAL_ANCHORS = 3
HIERARCHICAL_PER_QUERY = 2
HIERARCHICAL_TOP_K = 10
HIERARCHICAL_CONTEXT_MAX = 14
HIERARCHICAL_MAX_QUERIES = 6

# Cross-encoder повторно оценивает пары «вопрос–фрагмент» после hybrid-поиска.
# Работает на CPU через ONNX и не занимает видеопамять Qwen.
RERANK_ENABLED = True
RERANK_CANDIDATES = 12
RERANK_MODEL = "local/bge-reranker-v2-m3-int8"
RERANK_SOURCE = "woxpas-ai/bge-reranker-v2-m3-onnx"
RERANK_MODEL_FILE = "onnx/model_quantized.onnx"
RERANK_CACHE_DIR = BASE / "models" / "fastembed"
RERANK_THREADS = 6
RERANK_MAX_CHARS = 1800
RERANK_SCORE_CACHE_SIZE = 512  # число пар «вопрос–passage»; 0 отключает хранение
RERANK_FAST_CANDIDATES = 3
RERANK_BALANCED_CANDIDATES = 8

# Hybrid использует небольшую мультиязычную embedding-модель через локальную Ollama.
# Для установки: ollama pull embeddinggemma
EMBED_MODEL = "embeddinggemma"
EMBED_BATCH_SIZE = 32
EMBED_TIMEOUT = 600
EMBED_INDEX_KEEP_ALIVE = "10m"  # между пакетами во время индексации
EMBED_QUERY_KEEP_ALIVE = 0       # после поиска освобождаем память для Qwen
# Индексация может использовать свободную GPU автоматически. Короткий embedding
# вопроса считаем на CPU, чтобы не вытеснять Qwen из 8 ГБ видеопамяти.
EMBED_INDEX_NUM_GPU = None
EMBED_QUERY_NUM_GPU = 0
EMBED_QUERY_CACHE_SIZE = 128  # число embeddings запросов в памяти одного Searcher

# ---------------- Языковая модель ----------------
USE_LLM = True
HARDWARE_PROFILE = os.environ.get("RAG_HARDWARE_PROFILE", "AUTO").upper()
OLLAMA_URL = "http://127.0.0.1:11434"
LLM_MODEL = "qwen3:8b"
HARDWARE_ADAPTATION = True
LLM_MODEL_POLICY = os.environ.get("RAG_MODEL_POLICY", "AUTO").upper()  # AUTO / FIXED
LLM_MODEL_CANDIDATES = ("qwen3:1.7b", "qwen3:4b", "qwen3:8b")
HARDWARE_MEMORY_GUARD = True
HARDWARE_RAM_RESERVE_MB = 2048
HARDWARE_VRAM_RESERVE_MB = 512
HARDWARE_BENCHMARK_FILE = INDEX_DIR / "hardware-benchmark.json"
LLM_TEMPERATURE = 0.1
LLM_NUM_CTX = 4096
LLM_NUM_PREDICT = 900
LLM_TIMEOUT = 600
LLM_THINK = False        # для RAG-ответов глубокий thinking обычно только увеличивает задержку
LLM_KEEP_ALIVE = "15m"
# Обычные ответы формируются только из доказательств с дословными цитатами.
STRUCTURED_ANSWERS = True
ALLOW_UNVERIFIED_FALLBACK = False
MAX_EVIDENCE_ITEMS = 14
NLI_MODEL_DIR = os.environ.get("RAG_NLI_MODEL_DIR", "")
NLI_THRESHOLD = 0.9  # Некалиброванный порог softmax; не вероятность истинности.
EVIDENCE_NUM_CTX = 8192
EVIDENCE_NUM_PREDICT = 2000
JSON_RETRY_ATTEMPTS = 2
JSON_RETRY_EXTRA_TOKENS = 600
CONTEXT_OPTIMIZER_ENABLED = True
CONTEXT_TOKENIZER_DIR = ""  # явно подготовленный локальный tokenizer; иначе UTF-8 upper bound
CONTEXT_SAFETY_TOKENS = 128
CONTEXT_MIN_OUTPUT_TOKENS = 256
ADAPTIVE_RETRIEVAL_MAX_ROUNDS = 1
ADAPTIVE_RETRIEVAL_SECONDS = 20
ADAPTIVE_RETRIEVAL_MAX_QUERIES = 2
OVERVIEW_CONTEXT_CHUNKS = 14
OVERVIEW_MAX_SOURCES = 2

# ---------------- Учебные планы ----------------
# План строится по всему выбранному материалу, а не по нескольким top-k фрагментам.
LEARNING_PLAN_CONTEXT_CHUNKS = 14
LEARNING_PLAN_NUM_CTX = 8192
LEARNING_PLAN_NUM_PREDICT = 2600

# ---------------- Проверка знаний ----------------
# Запросы вида «создай тест из 10 вопросов» автоматически включают этот режим.
QUIZ_DEFAULT_QUESTIONS = 8
QUIZ_MIN_QUESTIONS = 3
QUIZ_MAX_QUESTIONS = 15
QUIZ_CONTEXT_CHUNKS = 10
QUIZ_NUM_CTX = 8192
QUIZ_NUM_PREDICT = 3000

# ---------------- Веб-загрузка документов ----------------
UPLOAD_MAX_MB = 50
ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".txt", ".md", ".csv", ".json", ".log", ".rst",
    ".html", ".htm", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"
}
OCR_ENABLED = True
OCR_LANG = "rus+eng"
OCR_DPI = 200
OCR_TIMEOUT = 180
PDF_LAYOUT_ENABLED = True

# Веб-интерфейс слушает только этот компьютер
WEB_HOST = "127.0.0.1"
WEB_PORT = 7860


@lru_cache(maxsize=1)
def get_hardware_info():
    from hardware_detector import detect_hardware
    return detect_hardware()


@lru_cache(maxsize=1)
def get_runtime_profile():
    """Detect hardware lazily; importing config never runs hardware probes."""
    from hardware_profiles import resolve_profile
    return resolve_profile(HARDWARE_PROFILE, get_hardware_info())


def llm_options(num_ctx=None, num_predict=None, temperature=None):
    """Return bounded Ollama options for the selected profile.

    AUTO uses a conservative profile. CPU profiles explicitly prevent Ollama from
    offloading layers to an unconfirmed accelerator. No model is downloaded or
    changed here.
    """
    profile = get_runtime_profile()
    requested_ctx = num_ctx or LLM_NUM_CTX
    requested_predict = num_predict or LLM_NUM_PREDICT
    options = {
        "temperature": LLM_TEMPERATURE if temperature is None else temperature,
        "num_ctx": min(requested_ctx, profile.context_tokens),
        "num_predict": min(requested_predict, profile.generation_tokens),
    }
    if profile.name.startswith("CPU_"):
        options["num_gpu"] = 0
        options["num_thread"] = profile.cpu_threads
    return options
