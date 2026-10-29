"""Проверка качества поиска: python eval.py [questions.csv] [--test]
CSV (разделитель ;): вопрос ; файл-источник ; текст, который должен быть во фрагменте
Если источник "-", вопрос не должен находить ничего релевантного (проверка отказа)."""
import csv
import sys
import time

import config
from rag import Searcher


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ("questions_test.csv" if config.TEST else "questions.csv")
    s = Searcher()
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.reader(f, delimiter=";"):
            if len(r) >= 3 and r[0].strip() and not r[0].startswith("#") and r[0].strip().lower() != "вопрос":
                rows.append([x.strip() for x in r[:3]])
    ok1 = ok3 = ok5 = 0
    rr = 0.0
    times = []
    n_pos = 0
    neg_ok = n_neg = 0
    print(f"Режим: {s.mode}; вопросов: {len(rows)}\n")
    for q, src, key in rows:
        t = time.time()
        hits = s.search(q, 5)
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
        ok5 += rank > 0
        rr += 1 / rank if rank else 0
        print(f"{'ОК ' if rank else 'НЕТ'} место={rank or '-'}  {q}")
    print("\n--- Итог ---")
    if n_pos:
        print(f"Recall@1: {ok1}/{n_pos} = {ok1 / n_pos:.0%}")
        print(f"Recall@3: {ok3}/{n_pos} = {ok3 / n_pos:.0%}")
        print(f"Recall@5: {ok5}/{n_pos} = {ok5 / n_pos:.0%}")
        print(f"MRR: {rr / n_pos:.3f}")
    if n_neg:
        print(f"Корректный отказ: {neg_ok}/{n_neg}")
    print(f"Среднее время поиска: {sum(times) / len(times) * 1000:.0f} мс")


if __name__ == "__main__":
    main()
