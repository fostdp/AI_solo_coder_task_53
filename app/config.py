from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    DATABASE_URL: str = "sqlite:///./summaries.db"
    MAX_TEXT_LENGTH: int = 2000
    MIN_SENTENCES: int = 3
    MAX_SENTENCES: int = 5
    SUMMARIZER_TYPE: str = "extractive"

    HF_API_TOKEN: Optional[str] = None
    HF_API_URL: str = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"
    HF_TIMEOUT: int = 30
    HF_MAX_RETRIES: int = 2

    LOCAL_MODEL_NAME: Optional[str] = None

    SUMMARIZER_FALLBACK_ENABLED: bool = True

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
