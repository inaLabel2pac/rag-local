"""Консольный поиск: python search.py "как оформить рапорт на отпуск"   (--test для тестового набора)
Без аргумента - интерактивный режим."""
import sys
import time

import config
from rag import Searcher


def show(s, q):
    t = time.time()
    hits = s.search(q)
    dt = (time.time() - t) * 1000
    if not hits:
        print("  Ничего не найдено в загруженных документах.\n")
        return
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        print(f"  [{i}] {m['source']}, стр. {m['page']}  | {m['section'] or '-'}  | оценка {h['score']}")
        print("      " + h["text"][:200].replace("\n", " ") + "...")
    print(f"  ({dt:.0f} мс)\n")


def main():
    s = Searcher()
    print(f"Индекс: {len(s.chunks)} фрагментов, {s.n_docs} документов, режим {s.mode}, собран {s.built}")
    if len(sys.argv) > 1:
        show(s, " ".join(sys.argv[1:]))
        return
    while True:
        try:
            q = input("Вопрос (пусто - выход): ").strip()
        except EOFError:
            break
        if not q:
            break
        show(s, q)


if __name__ == "__main__":
    main()
