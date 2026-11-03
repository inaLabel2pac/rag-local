"""Проверка качества поиска: python eval.py [questions.csv] [--test]
CSV: вопрос ; файл-источник ; обязательный текст ; дополнительные пункты через |
Если источник "-", вопрос не должен находить ничего релевантного (проверка отказа)."""
import csv
import sys
import time

import config
from rag import Searcher, retrieve_context


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ("questions_test.csv" if config.TEST else "questions.csv")
    s = Searcher()
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.reader(f, delimiter=";"):
            if len(r) >= 3 and r[0].strip() and not r[0].startswith("#") and r[0].strip().lower() != "вопрос":
                rows.append([x.strip() for x in (r[:4] + [""] * 4)[:4]])
    ok1 = ok3 = ok5 = ok10 = 0
    rr = 0.0
    times = []
    n_pos = 0
    neg_ok = n_neg = 0
    concept_scores = []
    print(f"Режим: {s.mode}; вопросов: {len(rows)}\n")
    for q, src, key, extra in rows:
        t = time.time()
        hits = retrieve_context(s, q)
        times.append(time.time() - t)
        if src == "-":
            n_neg += 1
            good = not hits
            neg_ok += good
            print(f"{'ОК ' if good else 'НЕТ'} (отказ) {q}  -> найдено {len(hits)}")
            continue
        n_pos += 1
        rank = 0
        for i, h in enumerate(hits, 1):
            if h["meta"]["source"] == src and key.lower() in h["text"].lower():
                rank = i
                break
        ok1 += rank == 1
        ok3 += 0 < rank <= 3
        ok5 += 0 < rank <= 5
        ok10 += 0 < rank <= 10
        rr += 1 / rank if rank else 0
        concepts = [key] + [item.strip() for item in extra.split("|") if item.strip()]
        source_text = "\n".join(hit["text"] for hit in hits if hit["meta"]["source"] == src).lower()
        covered = sum(concept.lower() in source_text for concept in concepts)
        coverage = covered / len(concepts)
        concept_scores.append(coverage)
        print(f"{'ОК ' if rank else 'НЕТ'} место={rank or '-'} полнота={coverage:.0%}  {q}")
    print("\n--- Итог ---")
    if n_pos:
        print(f"Recall@1: {ok1}/{n_pos} = {ok1 / n_pos:.0%}")
        print(f"Recall@3: {ok3}/{n_pos} = {ok3 / n_pos:.0%}")
        print(f"Recall@5: {ok5}/{n_pos} = {ok5 / n_pos:.0%}")
        print(f"Recall@10: {ok10}/{n_pos} = {ok10 / n_pos:.0%}")
        print(f"MRR: {rr / n_pos:.3f}")
        print(f"Полнота обязательных пунктов: {sum(concept_scores) / len(concept_scores):.0%}")
    if n_neg:
        print(f"Корректный отказ: {neg_ok}/{n_neg}")
    print(f"Среднее время поиска: {sum(times) / len(times) * 1000:.0f} мс")


if __name__ == "__main__":
    main()
