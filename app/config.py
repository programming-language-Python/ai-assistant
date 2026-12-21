from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Ollama отдаёт OpenAI-совместимый API по адресу http://127.0.0.1:11434/v1
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    chat_model: str = "gpt-oss:20b"
    chat_model_provider: str = "openai" # название билиотеки пишется (напр. google_genai, antropic)
    # Ollama не проверяет ключ, но OpenAI-клиенту нужна непустая строка
    chat_model_api_key: str = "ollama"
    chat_model_timeout: float = 120
    chat_model_max_retries: int = 2
    chat_model_reasoning_effort: str = "low"
    embedding_model: str = "bge-m3"
    embedding_dimensions: int = 1024
    database_url: str
    max_distance: float = 0.45

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        case_sensitive=False,
        extra="ignore"
    )


settings = Settings()
