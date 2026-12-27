from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk
from app.config import settings


# СТАЛО
# top_k - ограничение сколько ближайших векторов выдать. Получается как limit в БД
def search_chunks(db: Session, vector: list[float], top_k: int = 3):
    # # <=> - поиск самых ближайших векторов по нашему запросу (косинусовая близость)
    # # .fetchall() - получение всех результатов
    # return conn.execute(
    #     """
    #     SELECT id, content, embedding <=> %s AS distance
    #     FROM chunks
    #     ORDER BY distance
    #         LIMIT %s
    #     """, (question_vector, top_k)
    # ).fetchall()

    # переписали код под SQLAlchemy
    distance = Chunk.embedding.cosine_distance(vector)
    stmt = (
        select(
            Chunk.id, Chunk.content, distance
        )
        .where(distance <= settings.max_distance)
        .order_by(distance)
        .limit(top_k)
    )
    return db.execute(stmt).all()


# БЫЛО
# # top_k - ограничение сколько ближайших векторов выдать. Получается как limit в БД
# def search(question: str, top_k: int = 3):
#     with psycopg.connect(DATABASE_URL) as conn:
#         register_vector(conn)
#
#         question_vector = Vector(embed([question])[0])
#
#         # <=> - поиск самых ближайших векторов по нашему запросу (косинусовая близость)
#         # .fetchall() - получение всех результатов
#         return conn.execute(
#             """
#             SELECT id, content, embedding <=> %s AS distance
#             FROM chunks
#             ORDER BY distance
#                 LIMIT %s
#             """, (question_vector, top_k)
#         ).fetchall()


# СТАЛО
def add_chunks(db: Session, texts: list[str], vectors: list[list[float]]):
    new_chunks = [
        Chunk(content=text, embedding=vector)
        for text, vector in zip(texts, vectors)
    ]
    db.add_all(new_chunks)

# БЫЛО
# def index_documents():
#     # .glob("*") - все типы файлов
#     paths = (BASE_DIR / "data" / "docs").glob("*")
#     doc_texts = [path.read_text(encoding="utf-8") for path in paths]
#
#     with psycopg.connect(DATABASE_URL) as conn:
#         # установка расширения vector
#         conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
#         conn.execute(f"""
#             CREATE TABLE IF NOT EXISTS chunks (
#                 id SERIAL PRIMARY KEY,
#                 content TEXT NOT NULL,
#                 embedding vector({DIMENSIONS}) NOT NULL
#             )
#         """)
#         # чтоб postgresql понял что-то такое vector
#         register_vector(conn)
#
#         vectors = embed(texts=doc_texts)
#         for text, vector in zip(doc_texts, vectors):
#             conn.execute("""
#                          INSERT INTO chunks (content, embedding)
#                          VALUES (%s, %s)
#                          """, (text, Vector(vector)))
