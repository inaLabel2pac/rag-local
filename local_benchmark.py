"""Small reproducible local retrieval benchmark (does not download/load ML models)."""
from __future__ import annotations

import json
import argparse
import platform
import statistics
import time
from pathlib import Path

from hardware_detector import detect_hardware


def benchmark_search(searcher, queries, repeats=3, k=5):
    if repeats < 1:
        raise ValueError("repeats должен быть не меньше 1")
    queries = [str(query).strip() for query in queries if str(query).strip()]
    if not queries:
        raise ValueError("Нужен хотя бы один непустой запрос")
    cold_start = time.perf_counter()
    searcher.search(queries[0], k=k)
    first_ms = (time.perf_counter() - cold_start) * 1000
    timings, result_counts = [], []
    for _ in range(repeats):
        for query in queries:
            start = time.perf_counter()
            hits = searcher.search(query, k=k)
            timings.append((time.perf_counter() - start) * 1000)
            result_counts.append(len(hits))
    ordered = sorted(timings)
    p95_index = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    cache_info = getattr(searcher, "score_cache_info", None)
    return {
        "schema": 1, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(), "hardware": detect_hardware().to_dict(),
        "search_mode": getattr(searcher, "mode", "unknown"),
        "configured_search_mode": getattr(searcher, "configured_mode", getattr(searcher, "mode", "unknown")),
        "corpus_chunks": len(getattr(searcher, "chunks", [])),
        "queries": len(queries), "repeats": repeats, "k": k,
        "first_call_ms": round(first_ms, 3), "search_ms_median": round(statistics.median(timings), 3),
        "search_ms_p95": round(ordered[p95_index], 3),
        "mean_results": round(statistics.mean(result_counts), 3),
        "bm25_score_cache": cache_info() if callable(cache_info) else None,
    }


def write_benchmark(result, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальный benchmark поиска без загрузки моделей")
    parser.add_argument("--mode", choices=("bm25", "hybrid"), default="bm25")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--include-reranker", action="store_true",
                        help="Включить reranker в измерение поиска")
    parser.add_argument("--output", help="Путь для JSON-отчёта; по умолчанию печать в stdout")
    parser.add_argument("queries", nargs="*", default=[
        "скорость потока E1", "структура обучения цифровая дидактика",
        "настройка IP Asterisk",
    ])
    args = parser.parse_args(argv)

    import config
    from rag import Searcher
    if not args.include_reranker:
        config.RERANK_ENABLED = False
    start = time.perf_counter()
    searcher = Searcher(mode=args.mode)
    load_ms = (time.perf_counter() - start) * 1000
    report = benchmark_search(searcher, args.queries, repeats=args.repeats, k=args.top_k)
    report["index_load_ms"] = round(load_ms, 3)
    report["llm_model_configured"] = config.LLM_MODEL
    report["embedding_model_configured"] = config.EMBED_MODEL
    report["startup_fallback_warning"] = searcher.startup_warning
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        write_benchmark(report, args.output)
        print(f"Отчёт сохранён: {args.output}")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
