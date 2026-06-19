from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://search:search@localhost:5433/search"
    vector_backend: str = "pgvector"
    embedding_backend: str = "local"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    pinecone_api_key: str | None = None
    pinecone_index: str | None = None
    weaviate_url: str | None = None
    weaviate_api_key: str | None = None
    chunk_size: int = 600
    chunk_overlap: int = 80


settings = Settings()
