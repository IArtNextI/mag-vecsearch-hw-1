# Домашнее задание №1. Как искать?

Условие: [`01_what_is_vector_search/hw_1_ru.md`](../01_what_is_vector_search/hw_1_ru.md).
Отчёт с графиками, таблицами и выводами — в [`notebooks/hw1.ipynb`](notebooks/hw1.ipynb).

## Структура

```
hw_1/
├── pyproject.toml        # зависимости только этого задания (uv)
├── uv.lock
├── notebooks/hw1.ipynb   # отчёт: разделы 1.1–2.2 и выводы
├── src/hw1/
│   ├── distances_np.py   # dot / cosine / euclidean / manhattan на NumPy
│   ├── distances_py.py   # то же на чистом Python
│   ├── validate.py       # сверка со scikit-learn и между версиями
│   ├── benchmark.py      # Python vs NumPy
│   ├── data.py           # корпус вопросов из SetFit/qqp
│   ├── embeddings.py     # GloVe, эмбеддинги предложений (memmap), поиск соседей
│   └── visualize.py      # PCA / t-SNE / UMAP
└── data/                 # данные и кэш (в git не попадают)
```

## Установка

Нужен [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.13 uv скачает сам, если его нет в системе.

```bash
cd hw_1
uv sync
```

## Данные

1. **Датасет** [`SetFit/qqp`](https://huggingface.co/datasets/SetFit/qqp) скачивается автоматически через `datasets` при первом запуске ноутбука (около 150 МБ, в кэш `~/.cache/huggingface`).
2. **GloVe** нужно скачать вручную. Ноутбук ищет `data/glove.840B.300d.txt`; другой путь можно задать переменной окружения `GLOVE_PATH`.

   ```bash
   # 2.0 ГБ в архиве, 5.6 ГБ после распаковки; команды выполняются из hw_1/
   mkdir -p data
   curl -L -o data/glove.840B.300d.zip https://nlp.stanford.edu/data/glove.840B.300d.zip
   unzip data/glove.840B.300d.zip -d data        # Linux / macOS
   tar -xf data/glove.840B.300d.zip -C data      # Windows 10+ (встроенный bsdtar)
   ```

   Из файла читаются только слова, которые есть в корпусе. Результат кэшируется в `data/glove_subset.npz`, поэтому при повторных запусках исходный файл не нужен.

   Подойдёт и модель поменьше, `glove.6B` (822 МБ в архиве): `https://nlp.stanford.edu/data/glove.6B.zip`. Из неё нужен файл `glove.6B.300d.txt`, путь к нему передаётся через `GLOVE_PATH`. Код поддерживает обе модели, но цифры в отчёте посчитаны на 840B.

### Если вы на Windows

* В PowerShell вместо `mkdir -p data` пишите `mkdir data`.
* В Windows PowerShell 5.1 `curl` — это алиас `Invoke-WebRequest`. Пишите `curl.exe` явно, иначе 2 ГБ будут качаться очень долго.
* `tar -xf` встроен в Windows 10 и новее и умеет распаковывать zip. Нужно около 8 ГБ свободного места: архив плюс распакованный файл. Архив после распаковки можно удалить.
* Переменная окружения в PowerShell задаётся так: `$env:GLOVE_PATH = "D:\glove\glove.840B.300d.txt"`.
* Предупреждение `huggingface_hub` о symlinks безопасно, его можно отключить: `$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"`.
* Первый запуск UMAP компилирует код через numba, это добавляет 10–30 секунд.

## Запуск

```bash
uv run python -m hw1.validate          # раздел 1.1: проверки allclose
uv run python -m hw1.benchmark         # раздел 1.2: таблица времени (около 1 минуты)

# весь отчёт целиком (около 5 минут, большая часть уходит на t-SNE для 25k точек)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/hw1.ipynb
# или интерактивно
uv run --with jupyterlab jupyter lab notebooks/hw1.ipynb
```

## Качество кода

Ruff (линтер и форматтер) и pre-commit; конфиг лежит в корне репозитория.

```bash
uv run ruff check . && uv run ruff format --check .
uv run pre-commit install             # один раз, хуки на каждый коммит
uv run pre-commit run --all-files
```
