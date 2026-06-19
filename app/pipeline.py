import uuid

from app.chunking import split_text
from app.config import settings
from app.embeddings import embed_query, embed_texts
from app.models import IndexRequest, IndexResponse, SearchHit, SearchRequest, SearchResponse
from app.stores.base import VectorRecord, VectorStore
from app.stores.pgvector_store import PgVectorStore
from app.stores.pinecone_store import PineconeStore
from app.stores.weaviate_store import WeaviateStore


def get_store() -> VectorStore:
    backend = settings.vector_backend.lower()
    if backend == "pinecone":
        return PineconeStore()
    if backend == "weaviate":
        return WeaviateStore()
    return PgVectorStore()


def index_document(body: IndexRequest) -> IndexResponse:
    chunks = split_text(body.text)
    vectors = embed_texts(chunks)
    store = get_store()
    store.ensure_collection(body.collection, len(vectors[0]))

    records = []
    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
        records.append(
            VectorRecord(
                id=str(uuid.uuid4()),
                collection=body.collection,
                text=chunk,
                vector=vector,
                metadata={**body.metadata, "chunk_index": str(idx)},
            )
        )
    store.upsert(records)
    return IndexResponse(collection=body.collection, chunks_indexed=len(records))


def search_collection(body: SearchRequest) -> SearchResponse:
    vector = embed_query(body.query)
    store = get_store()
    hits = store.search(body.collection, vector, body.top_k)
    response_hits = [
        SearchHit(
            id=record.id,
            score=round(score, 4),
            text=record.text,
            metadata=record.metadata,
        )
        for record, score in hits
    ]
    return SearchResponse(collection=body.collection, hits=response_hits)
