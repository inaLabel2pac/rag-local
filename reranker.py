"""Локальное переранжирование поисковых кандидатов через ONNX cross-encoder."""
import threading

import config

_MODEL = None
_REGISTERED = False
_LOCK = threading.RLock()


def _register_model():
    global _REGISTERED
    if _REGISTERED:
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
    _REGISTERED = True


def load_reranker(local_files_only=True):
    """Лениво загружает CPU-модель. В рабочем режиме сеть всегда запрещена."""
    global _MODEL
    with _LOCK:
        if _MODEL is not None:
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
        return _MODEL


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
    try:
        with _LOCK:
            scores = [float(score) for score in scorer.rerank(question, passages)]
    except Exception as e:
        raise RuntimeError("Reranker не смог оценить найденные фрагменты") from e
    if len(scores) != len(hits):
        raise RuntimeError("Reranker вернул некорректное число оценок")
    ranked = []
    for original_rank, (hit, score) in enumerate(zip(hits, scores), 1):
        item = dict(hit)
        item["retrieval_rank"] = original_rank
        item["rerank_score"] = round(score, 5)
        ranked.append(item)
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:limit]
