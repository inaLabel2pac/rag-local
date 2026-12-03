"""Локальное переранжирование поисковых кандидатов через ONNX cross-encoder."""
import threading
import itertools
import math
import weakref

import config
from runtime_cache import SingleFlightLRU

_MODEL = None
_MODEL_CONFIG = None
_REGISTERED = set()
_LOCK = threading.RLock()
_SCORE_CACHE = SingleFlightLRU(config.RERANK_SCORE_CACHE_SIZE)
_MODEL_IDENTITIES = {}
_NEXT_IDENTITY = itertools.count()


def _register_model():
    if config.RERANK_MODEL.lower() in _REGISTERED:
        return
    try:
        from fastembed.common.model_description import ModelSource
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as e:
        raise RuntimeError("Для reranker установи зависимости: pip install -r requirements.txt") from e
    names = {item["model"].lower() for item in TextCrossEncoder.list_supported_models()}
    if config.RERANK_MODEL.lower() not in names:
        TextCrossEncoder.add_custom_model(
            model=config.RERANK_MODEL,
            sources=ModelSource(hf=config.RERANK_SOURCE),
            model_file=config.RERANK_MODEL_FILE,
            description="Multilingual BGE v2 M3 reranker, ONNX INT8",
            license="Apache-2.0",
            size_in_gb=0.55,
        )
    _REGISTERED.add(config.RERANK_MODEL.lower())


def load_reranker(local_files_only=True):
    """Лениво загружает CPU-модель. В рабочем режиме сеть всегда запрещена."""
    global _MODEL, _MODEL_CONFIG
    with _LOCK:
        signature = (config.RERANK_MODEL, config.RERANK_SOURCE, config.RERANK_MODEL_FILE,
                     str(config.RERANK_CACHE_DIR), config.RERANK_THREADS, local_files_only)
        if _MODEL is not None and _MODEL_CONFIG == signature:
            return _MODEL
        _register_model()
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        try:
            _MODEL = TextCrossEncoder(
                model_name=config.RERANK_MODEL,
                cache_dir=str(config.RERANK_CACHE_DIR),
                threads=config.RERANK_THREADS,
                cuda=False,
                local_files_only=local_files_only,
            )
        except Exception as e:
            raise RuntimeError(
                "Локальная модель reranker не найдена. Выполни: python download_reranker.py"
            ) from e
        _MODEL_CONFIG = signature
        return _MODEL


def _model_identity(model):
    """Never retain a heavy model in cache keys or reuse an id after collection."""
    identity = id(model)
    with _LOCK:
        existing = _MODEL_IDENTITIES.get(identity)
        if existing and existing[0]() is model:
            return existing[1]

        def forget(reference):
            with _LOCK:
                current = _MODEL_IDENTITIES.get(identity)
                if current and current[0] is reference:
                    _MODEL_IDENTITIES.pop(identity, None)

        try:
            reference = weakref.ref(model, forget)
        except TypeError:
            return None  # Rare non-weakrefable injected backends are not cached.
        token = next(_NEXT_IDENTITY)
        _MODEL_IDENTITIES[identity] = (reference, token)
        return token


def reranker_cache_info():
    return _SCORE_CACHE.info()


def rerank_hits(question, hits, limit, model=None):
    """Сортирует фрагменты по релевантности всей пары «вопрос–текст»."""
    if not hits or limit <= 0:
        return []
    if len(hits) == 1:
        only = dict(hits[0])
        only["rerank_score"] = None
        return [only]
    passages = [
        (f"{hit['meta'].get('section', '')}\n{hit['text']}").strip()[:config.RERANK_MAX_CHARS]
        for hit in hits
    ]
    scorer = model or load_reranker(local_files_only=True)

    def evaluate(batch):
        try:
            with _LOCK:
                scores = [float(score) for score in scorer.rerank(question, batch)]
        except Exception as error:
            raise RuntimeError("Reranker не смог оценить найденные фрагменты") from error
        if len(scores) != len(batch) or any(not math.isfinite(score) for score in scores):
            raise RuntimeError("Reranker вернул некорректные оценки")
        return scores

    identity = _model_identity(scorer)
    if identity is None:
        scores = evaluate(passages)
    else:
        keys = [(identity, config.RERANK_MODEL, question, passage) for passage in passages]

        def compute(missing):
            scores = evaluate([key[-1] for key in missing])
            return dict(zip(missing, scores))

        scores = _SCORE_CACHE.get_many_or_compute(keys, compute, config.RERANK_SCORE_CACHE_SIZE)
    ranked = []
    for original_rank, (hit, score) in enumerate(zip(hits, scores), 1):
        item = dict(hit)
        item["retrieval_rank"] = original_rank
        item["rerank_score"] = round(score, 5)
        ranked.append(item)
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:limit]
