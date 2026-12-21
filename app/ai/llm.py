from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.config import settings


@cache  # чтоб не создавался один и тот же объект
def get_llm() -> BaseChatModel:
    return init_chat_model(
        model=settings.chat_model,
        model_provider=settings.chat_model_provider,
        base_url=settings.ollama_base_url, # TODO нужен?
        api_key=settings.chat_model_api_key,
        timeout=settings.chat_model_timeout,
        max_retries=settings.chat_model_max_retries,
        reasoning_effort=settings.chat_model_reasoning_effort,
    )
