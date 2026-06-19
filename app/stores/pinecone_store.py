from pinecone import Pinecone, ServerlessSpec

from app.config import settings
from app.stores.base import VectorRecord, VectorStore


class PineconeStore(VectorStore):
    def __init__(self) -> None:
        if not settings.pinecone_api_key or not settings.pinecone_index:
            raise RuntimeError("PINECONE_API_KEY and PINECONE_INDEX are required")
        self._client = Pinecone(api_key=settings.pinecone_api_key)
        self._index = self._client.Index(settings.pinecone_index)

    def ensure_collection(self, collection: str, dimensions: int) -> None:
        existing = {index["name"] for index in self._client.list_indexes()}
        if settings.pinecone_index not in existing:
            self._client.create_index(
                name=settings.pinecone_index,
                dimension=dimensions,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        payload = []
        for record in records:
            payload.append(
                {
                    "id": record.id,
                    "values": record.vector,
                    "metadata": {
                        "collection": record.collection,
                        "text": record.text,
                        **record.metadata,
                    },
                }
            )
        self._index.upsert(vectors=payload)

    def search(self, collection: str, vector: list[float], top_k: int) -> list[tuple[VectorRecord, float]]:
        response = self._index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            filter={"collection": collection},
        )
        hits: list[tuple[VectorRecord, float]] = []
        for match in response.get("matches", []):
            meta = match.get("metadata", {})
            record = VectorRecord(
                id=match["id"],
                collection=meta.get("collection", collection),
                text=meta.get("text", ""),
                vector=vector,
                metadata={k: str(v) for k, v in meta.items() if k not in {"collection", "text"}},
            )
            hits.append((record, float(match.get("score", 0.0))))
        return hits
