import os
import sys
from enum import StrEnum
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from pgvector import Vector
from pgvector.psycopg import register_vector

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent  # получили путь до папки ai_assistant

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-m3")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-oss:20b")
DIMENSIONS = 1024
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")

DATABASE_URL = os.environ["DATABASE_URL"]


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str]) -> list[list[float]]:
    with OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL) as client:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
            encoding_format="float",
        )
        # index на случай, если сервер вернул элементы не по порядку
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]


def index_documents():
    # .glob("*") - все типы файлов
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text(encoding="utf-8") for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        # установка расширения vector
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
        """)
        # чтоб postgresql понял что-то такое vector
        register_vector(conn)

        vectors = embed(texts=doc_texts)
        for text, vector in zip(doc_texts, vectors):
            conn.execute("""
                         INSERT INTO chunks (content, embedding)
                         VALUES (%s, %s)
                         """, (text, Vector(vector)))


# top_k - ограничение сколько ближайших векторов выдать. Получается как limit в БД
def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(embed([question])[0])

        # <=> - поиск самых ближайших векторов по нашему запросу (косинусовая близость)
        # .fetchall() - получение всех результатов
        return conn.execute(
            """
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
                LIMIT %s
            """, (question_vector, top_k)
        ).fetchall()


def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы")
        return

    while True:
        question = input("Введите вопрос: ")

        for id, content, distance in search(question):
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("----------------------")


if __name__ == "__main__":
    main()
