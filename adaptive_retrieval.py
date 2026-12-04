"""Bounded lexical-only gap retrieval; document scope and original source IDs survive."""
import time

import config
from applicability import select_applicable
from query_router import classify_intent


def retrieve_missing(searcher, question, missing, hits, sources=None, control=None):
    if not hasattr(searcher, "search"):
        return hits, {"queries": [], "added": 0}
    started = time.monotonic()
    if config.ADAPTIVE_RETRIEVAL_MAX_QUERIES <= 0 or config.ADAPTIVE_RETRIEVAL_SECONDS <= 0:
        return hits, {"queries": [], "added": 0}
    queries = []
    for gap in missing if isinstance(missing, list) else []:
        if isinstance(gap, str) and gap.strip():
            query = str(question)[:1000] + " " + gap.strip()[:300]
            if query not in queries:
                queries.append(query)
        if len(queries) >= min(2, max(0, config.ADAPTIVE_RETRIEVAL_MAX_QUERIES)):
            break
    result = list(hits)
    limit = max(len(hits), config.HIERARCHICAL_CONTEXT_MAX + 6)
    seen = {hit["id"] for hit in result}
    executed = []
    for query in queries:
        if control:
            control.check()
        if time.monotonic() - started >= config.ADAPTIVE_RETRIEVAL_SECONDS or len(result) >= limit:
            break
        found = searcher.search(query, k=3, sources=sources, mode="BALANCED", lexical_only=True)
        found, clarification = select_applicable(question, found, classify_intent(question))
        executed.append(query)
        if clarification:
            continue
        for hit in found:
            if hit["id"] not in seen and len(result) < limit:
                result.append({**hit, "targeted_gap_retrieval": True})
                seen.add(hit["id"])
    return result, {"queries": executed, "added": len(result) - len(hits),
                    "search_ms": round((time.monotonic() - started) * 1000, 3)}
