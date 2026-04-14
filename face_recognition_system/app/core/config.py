from pydantic_settings import BaseSettings
from typing import Optional
import os

# Get project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Settings(BaseSettings):
    database_url: str
    secret_key: str
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 1440
    faiss_index_path: str = os.path.join(PROJECT_ROOT, "storage", "models", "faiss.index")
    storage_path: str = os.path.join(PROJECT_ROOT, "storage", "faces")
    similarity_threshold: float = 0.75
    max_images_per_person: int = 10
    embeddings_per_person: int = 5

    class Config:
        env_file = ".env"


settings = Settings()
