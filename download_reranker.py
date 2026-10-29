"""Однократная загрузка reranker: python download_reranker.py"""
import os

import config

# config запрещает сетевые обращения в рабочем процессе. Этот отдельный установочный
# скрипт временно разрешает только загрузку явно указанной модели.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from reranker import load_reranker  # noqa: E402


def main():
    model = load_reranker(local_files_only=False)
    scores = list(model.rerank(
        "Какова скорость потока E1?",
        ["Номинальная скорость E1 равна 2048 кбит/с.",
         "SIP используется для установления сеанса связи."],
    ))
    if len(scores) != 2 or scores[0] <= scores[1]:
        raise RuntimeError("Модель загружена, но не прошла контрольный пример")
    print(f"Reranker готов: {config.RERANK_MODEL}; контрольные оценки: {scores}")


if __name__ == "__main__":
    main()
