from enum import StrEnum

from openai import OpenAI

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str]) -> list[list[float]]:
    with OpenAI(api_key="ollama", base_url=settings.ollama_base_url) as client:
        response = client.embeddings.create(
            model=settings.embedding_model,
            input=texts,
            encoding_format="float",
            dimensions=settings.embedding_dimensions
        )
        # index на случай, если сервер вернул элементы не по порядку
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
