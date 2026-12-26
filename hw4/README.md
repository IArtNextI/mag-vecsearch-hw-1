# ДЗ-4. Sparse models и гибридный поиск

BM25, SPLADE и OpenSearch v3 GTE в Qdrant, гибридный поиск с fusion и reranking, пайплайн для соревнования. Датасет — [SciFact](https://huggingface.co/datasets/mteb/scifact). Замеры и выводы — в [report.md](report.md).

## Установка

Нужны [uv](https://docs.astral.sh/uv/), Docker с Compose, `curl`, свободные порты 6333 и 6334 и около 4 ГБ на диске для моделей. Команды выполняются из каталога `hw4`.

```bash
uv sync --locked --extra cpu      # или --extra gpu, Python 3.13 uv поставит сам
./scripts/start_qdrant.sh         # Qdrant 1.20.4 в Docker
uv run --no-sync python -m hw4.download   # датасет и веса моделей в hw4/data
```

Нужна ровно одна из групп `cpu` и `gpu`. С `gpu` документы кодируются на видеокарте (драйвер NVIDIA 580 или новее, CUDA ставится из PyPI). Запросы всегда кодируются на CPU. Флаг `--no-sync` нужен, чтобы `uv run` не удалил выбранную группу.

## Запуск

| Команда | Раздел | Что делает |
|---|---|---|
| `uv run --no-sync python -m hw4.sparse_upload` | 2.1 | Коллекция `hw4`: тексты, индекс BM25, три поля со sparse vectors |
| `uv run --no-sync python -m hw4.sparse_search` | 2.2–2.3 | Поиск четырьмя методами и SPLADE с готовыми эмбеддингами |
| `uv run --no-sync python -m hw4.hybrid_upload` | 3.1, 3.2.2 | Dense embeddings в `hw4`, коллекция `hw4_colbert` |
| `uv run --no-sync python -m hw4.hybrid_search` | 3.2 | RRF, DBSF, ColBERT, кросс-энкодер |
| `uv run --no-sync python -m hw4.final_upload` | 4 | Коллекция `hw4_final` |
| `uv run --no-sync python -m hw4.final_experiments` | 4 | Перебор весов слияния и реранкера |
| `uv run --no-sync python -m hw4.final_search` | 4 | Итоговый пайплайн с лучшими весами без реранкера |

`final_experiments` печатает лучшие веса без реранкера и лучший вариант среди всех. В `BEST` в `final_search.py` вручную вписан вариант без реранкера.

Всё подряд, включая установку и скачивание, запускает `./scripts/run_all.sh gpu` (или `cpu`).

Тестам не нужны ни датасет, ни модели, ни Qdrant: `uv run --no-sync pytest`. Остановить Qdrant и удалить его данные: `docker compose down -v`.
