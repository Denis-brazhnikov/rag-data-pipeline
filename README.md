# RAG Data Preparation, Chunking, Embeddings & Vector Store Pipeline

Production-ready пайплайн для подготовки данных, нарезки на чанки, векторизации (Embeddings) и индексации в векторную базу данных для систем Retrieval-Augmented Generation (RAG). Проект спроектирован с упором на воспроизводимость, отказоустойчивость и прозрачность происхождения данных (Data Lineage).

## 🏗️ Архитектура проекта

Проект разделен на четыре независимых пайплайна (паттерн **Facade**), чтобы соблюсти принцип единственной ответственности (Single Responsibility).

### 1. Data Preparation Pipeline (Подготовка данных)
Отвечает за извлечение чистого текста из сырых файлов и первичную фильтрацию:
*   **Loading** (`LlamaIndex`) — сканирование директории, фильтрация по расширениям, генерация стабильных хэшей (SHA-256).
*   **Parsing** (`Unstructured`) — семантическое извлечение элементов (Title, NarrativeText, таблицы).
*   **Cleaning** — удаление boilerplate (cookie-баннеры, меню), расчет первичных Quality Signals.
*   **Normalization** (`spaCy`) — Unicode NFKC, приведение текста к единому виду.
*   **Deduplication** — комбинированный подход: `SHA-256` (для точных дублей) и `MinHash LSH` (для near-duplicates).
*   **Structuring** — сборка документов, генерация метадаты Lineage и Hierarchy.
*   **Exporting** — атомарная запись в `JSON`/`JSONL` и генерация `manifest.json`.

### 2. Chunking Pipeline (Нарезка на чанки)
Подготавливает очищенные документы к этапу генерации эмбеддингов:
*   **Loading** — потоковое чтение `dataset.jsonl` с Pydantic-валидацией.
*   **Splitting** — **Semantic Block Packing**. Текст разбивается на логические блоки (абзацы), которые затем упаковываются в чанки с жестким контролем лимита токенов (`tiktoken`).
*   **Validation** — **Fail-fast** валидация (остановка при критических ошибках), расчет Quality Signals.
*   **Exporting** — **Транзакционное** сохранение файлов через временную директорию (защита от рассинхрона данных).

### 3. Embeddings Pipeline (Векторизация)
Превращает текстовые чанки в векторные представления для семантического поиска:
*   **Loading** — чтение `chunks.jsonl` со строгой валидацией данных.
*   **Embedding** — расчет векторов батчами (динамический batching по токенам) с использованием модели `multilingual-e5-small` (размерность 384) и механизмом retry (`tenacity`).
*   **Validation** — проверка на `NaN`, `Infinity` и соответствие размерности.
*   **L2-Normalization** — нормализация векторов для корректного косинусного сходства.
*   **Exporting** — транзакционное сохранение `embeddings.json`, `embeddings.jsonl` и `manifest.json` с полной трассировкой.

### 4. Vector Store Pipeline (Индексация в Qdrant)
Загружает готовые эмбеддинги в векторную базу данных (Qdrant Local Mode) для семантического поиска:
*   **Loading** — чтение `embeddings.jsonl` с жесткой проверкой на наличие метадаты, текста и отсутствие `NaN`/`Infinity`.
*   **Indexing** — создание коллекции с метрикой Cosine и батчевая загрузка точек. Используется детерминированный `uuid5` для стабильных ID.
*   **Validation** — сверка количества загруженных точек с исходным файлом, проверка payload и текста.
*   **Search (Smoke Test)** — тестовый поиск по векторам для проверки Self-Match (возвращается ли запрашиваемый чанк на первое место).
*   **Exporting** — сохранение `manifest.json`, `validation.json` и `search_results.json`.

## 🛠️ Стек технологий
*   **Python 3.10+**
*   **Pydantic** (строгая валидация конфигурации и метадаты)
*   **Prefect** (гранулярная оркестрация пайплайнов)
*   **MLflow** (трекинг экспериментов, параметров и метрик)
*   **LlamaIndex / Unstructured** (загрузка и парсинг)
*   **Tiktoken** (подсчет токенов)
*   **Datasketch** (MinHash для поиска near-duplicates)
*   **Sentence-Transformers** (локальный расчет эмбеддингов)
*   **Qdrant** (векторная база данных, локальный режим)
*   **Tenacity** (retry-механизм с exponential backoff)
*   **Pytest** (юнит-тестирование)

## 📌 Ключевые инженерные особенности
*   **Semantic Block Packing:** Текст не режется слепо. Сначала выделяются абзацы (Semantic Blocks), которые затем упаковываются в чанки. Это предотвращает разрыв таблиц и логических блоков.
*   **Точные Offsets (Attribution):** Каждый чанк хранит координаты `chunk_start_char` и `chunk_end_char` относительно исходного документа. Это необходимо для точного цитирования (highlighting).
*   **Гранулярный Prefect:** Каждая стадия (load, split, validate, export) — это отдельная `@task` с возможностью ретрая и трекинга в UI.
*   **Транзакционный экспорт:** Все файлы (`.json`, `.jsonl`, `manifest.json`) пишутся во временную папку и только потом переносятся в целевую.
*   **Стабильные ID (UUID5):** При индексации в Qdrant используются детерминированные ID. При повторном запуске данные перезапишутся, а не задублируются.
*   **Self-Match Validation:** После индексации выполняется поиск по векторам из базы. Если система не находит саму себя — значит, индекс собран некорректно.

## 🚀 Как запустить

1. Установите зависимости:
```bash
pip install -r requirements.txt
```

2. Запустите пайплайны последовательно (по умолчанию используется Prefect):
```bash
# Шаг 1: Подготовка данных (создаст dataset.jsonl в data/prepared/)
python -m src.rag_prep.cli prepare

# Шаг 2: Нарезка на чанки (создаст chunks.jsonl в data/chunks/)
python -m src.rag_prep.cli chunk

# Шаг 3: Расчет эмбеддингов (создаст embeddings.jsonl в data/embeddings/)
python -m src.rag_prep.cli embed

# Шаг 4: Индексация и тестовый поиск в Qdrant (создаст артефакты в data/vector_store/)
python -m src.rag_prep.cli vector-store
```

3. Для отладки можно запускать пайплайны без оркестратора (напрямую, добавив флаг `--no-prefect`):
```bash
python -m src.rag_prep.cli vector-store --no-prefect
```

## 📂 Артефакты после запуска
*   **Подготовка:** `data/prepared/dataset.json`, `dataset.jsonl`, `manifest.json`.
*   **Чанкинг:** `data/chunks/chunks.json`, `chunks.jsonl`, `manifest.json`.
*   **Эмбеддинги:** `data/embeddings/embeddings.json`, `embeddings.jsonl`, `manifest.json`.
*   **Vector Store:** `data/vector_store/validation.json`, `search_results.json`, `manifest.json`, а также локальная база `data/qdrant_storage/`.

## 🧪 Запуск тестов
Для проверки стабильности генерации ID и валидации моделей выполните:
```bash
pytest tests/
```

## 📊 Мониторинг (MLflow)
Для просмотра метрик экспериментов (параметры нарезки, ошибки валидации, качество векторного поиска) запустите локальный сервер MLflow:
```bash
mlflow ui
```
Затем откройте в браузере `http://127.0.0.1:5000`.