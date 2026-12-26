from pgvector.sqlalchemy import Vector
from sqlalchemy import Index
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import settings


class Base(DeclarativeBase):
    pass


class Chunk(Base):
    __tablename__ = "chunks"
    # HNSW индекс
    __table_args__ = (
        Index(
            "ix_chunks_embedding",  # название
            "embedding",  # на что навешиваем индекс. На поле embedding
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"}  # ускоряет поиск по косинусовому растоянию
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    content: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(
        Vector(settings.embedding_dimensions)
    )
