# AI Assistant — RAG-ассистент поддержки SaaS

Сервис отвечает на вопросы пользователей по базе знаний SaaS-сервиса с помощью RAG (Retrieval-Augmented Generation): находит релевантные фрагменты документов в PostgreSQL с расширением `pgvector` и передаёт их языковой модели вместе с вопросом.

## Возможности

- Ответы на вопросы по документации из `data/docs/*.md`
- Векторный поиск релевантных фрагментов (косинусная близость, `pgvector`)
- Генерация ответа через LLM с указанием ID использованных фрагментов
- HTTP API на FastAPI: эндпоинт `POST /ask`
- Миграции БД через Alembic
- Локальный запуск моделей через Ollama (OpenAI-совместимый API)

## Стек

- Python 3.11+
- FastAPI + Uvicorn
- LangChain (`langchain`, `langchain-openai`, `langchain-text-splitters`)
- SQLAlchemy 2 + Alembic
- PostgreSQL 17 + `pgvector` (`pgvector/pgvector:pg17`)
- Ollama (`bge-m3` для эмбеддингов, `gpt-oss:20b` для генерации)
- Docker Compose для базы данных

## Структура проекта

```text
.
├── alembic/                  # конфигурация и миграции Alembic
├── app/
│   ├── ai/
│   │   ├── embedding.py      # получение эмбеддингов через Ollama
│   │   ├── llm.py            # инициализация чат-модели
│   │   └── prompts.py        # системный промпт
│   ├── api/
│   │   └── ask.py            # эндпоинт POST /ask
│   ├── db/
│   │   ├── models.py         # SQLAlchemy-модели (Chunk)
│   │   └── session.py        # engine, SessionLocal, get_db
│   ├── repositories/
│   │   └── chunks.py         # запросы к таблице chunks
│   ├── schemas/
│   │   └── ask.py            # Pydantic-схемы запроса/ответа
│   ├── scripts/
│   │   └── index_documents.py# индексация документов
│   ├── services/
│   │   ├── chat.py           # RAG-цепочка ответа
│   │   └── knowledge.py      # поиск контекста по базе знаний
│   ├── config.py             # настройки из .env
│   └── main.py               # приложение FastAPI
├── data/docs/                # документы базы знаний (.md)
├── scripts/                  # дополнительные скрипты
├── docker-compose.yml        # PostgreSQL + pgvector
├── alembic.ini
├── requirements.txt
└── .env.example
```

## Быстрый старт

### 1. Виртуальное окружение и зависимости

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Установка зависимостей:

```bash
pip install -r requirements.txt
```

### 2. Настройка окружения

Скопируйте `.env.example` в `.env` и при необходимости отредактируйте:

```bash
cp .env.example .env
```

Пример `.env`:

```env
DATABASE_URL=postgresql+psycopg://course:course@127.0.0.1:55432/ai_course
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
EMBEDDING_MODEL=bge-m3
CHAT_MODEL=gpt-oss:20b
CHAT_MODEL_PROVIDER=openai
CHAT_MODEL_API_KEY=ollama
```

Основные переменные:

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `DATABASE_URL` | — (обязательна) | Подключение к PostgreSQL |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-совместимый URL Ollama |
| `CHAT_MODEL` | `gpt-oss:20b` | Модель для генерации ответа |
| `CHAT_MODEL_PROVIDER` | `openai` | Провайдер для `init_chat_model` |
| `CHAT_MODEL_API_KEY` | `ollama` | API-ключ (Ollama не проверяет, но клиенту нужна строка) |
| `CHAT_MODEL_TIMEOUT` | `120` | Таймаут запроса к LLM, сек |
| `CHAT_MODEL_MAX_RETRIES` | `2` | Количество повторных попыток |
| `CHAT_MODEL_REASONING_EFFORT` | `low` | Уровень reasoning для модели |
| `EMBEDDING_MODEL` | `bge-m3` | Модель эмбеддингов |
| `EMBEDDING_DIMENSIONS` | `1024` | Размерность векторов |
| `MAX_DISTANCE` | `0.45` | Порог расстояния (зарезервировано) |

### 3. Запуск PostgreSQL

```bash
docker-compose up --build
```

Поднимается контейнер `pgvector/pgvector:pg17` с БД `ai_course` на порту `55432`.

### 4. Применение миграций

```bash
alembic upgrade head
```

Миграция создаёт расширение `vector` и таблицу `chunks` с колонкой `embedding vector(1024)`.

### 5. Запуск Ollama и загрузка моделей

Убедитесь, что Ollama запущена, затем загрузите модели:

```bash
ollama pull bge-m3
ollama pull gpt-oss:20b
```

### 6. Индексация документов

Поместите `.md`-файлы в `data/docs/` и выполните:

```bash
python -m app.scripts.index_documents
```

Скрипт читает документы, разбивает их на чанки (1000 символов с перекрытием 100), считает эмбеддинги и сохраняет в таблицу `chunks`.

> Повторный запуск индексации добавляет чанки заново. Если нужна чистая переиндексация, предварительно очистите таблицу `chunks`.

### 7. Запуск API

```bash
uvicorn app.main:app --reload
```

Сервис будет доступен по адресу `http://127.0.0.1:8000`, интерактивная документация — `http://127.0.0.1:8000/docs`.

## Использование API

`POST /ask`

Запрос:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Как сбросить пароль?"}'
```

Ответ:

```json
{
  "answer": "Ответ ассистента со ссылками на фрагменты [1]."
}
```

## Как работает RAG

1. Документы из `data/docs/` разбиваются на чанки и индексируются в `chunks`.
2. Вопрос пользователя преобразуется в вектор моделью `bge-m3`.
3. В PostgreSQL ищутся `top_k = 3` ближайших чанка по косинусному расстоянию (`<=>`).
4. Найденный контекст и вопрос подставляются в промпт и отправляются в LLM (`gpt-oss:20b`).
5. Модель отвечает на русском, опираясь только на контекст, и указывает ID использованных фрагментов.
