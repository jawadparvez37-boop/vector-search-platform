from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    collection: str = Field(min_length=2, max_length=64)
    text: str = Field(min_length=3, max_length=20000)
    metadata: dict[str, str] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    collection: str = Field(min_length=2, max_length=64)
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchHit(BaseModel):
    id: str
    score: float
    text: str
    metadata: dict[str, str]


class IndexResponse(BaseModel):
    collection: str
    chunks_indexed: int


class SearchResponse(BaseModel):
    collection: str
    hits: list[SearchHit]
