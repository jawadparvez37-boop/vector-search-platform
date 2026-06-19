import weaviate
from weaviate.classes.config import Configure, Property, DataType

from app.config import settings
from app.stores.base import VectorRecord, VectorStore

CLASS_NAME = "VectorDocument"


class WeaviateStore(VectorStore):
    def __init__(self) -> None:
        if not settings.weaviate_url:
            raise RuntimeError("WEAVIATE_URL is required")

        auth = None
        if settings.weaviate_api_key:
            auth = weaviate.auth.AuthApiKey(settings.weaviate_api_key)

        self._client = weaviate.connect_to_custom(
            http_host=settings.weaviate_url.replace("https://", "").replace("http://", ""),
            http_port=443 if settings.weaviate_url.startswith("https") else 8080,
            http_secure=settings.weaviate_url.startswith("https"),
            grpc_host=settings.weaviate_url.replace("https://", "").replace("http://", ""),
            grpc_port=50051,
            grpc_secure=settings.weaviate_url.startswith("https"),
            auth_credentials=auth,
        )

    def ensure_collection(self, collection: str, dimensions: int) -> None:
        if not self._client.collections.exists(CLASS_NAME):
            self._client.collections.create(
                name=CLASS_NAME,
                vectorizer_config=Configure.Vectorizer.none(),
                properties=[
                    Property(name="collection", data_type=DataType.TEXT),
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="metadata", data_type=DataType.TEXT),
                ],
            )

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        col = self._client.collections.get(CLASS_NAME)
        with col.batch.dynamic() as batch:
            for record in records:
                batch.add_object(
                    properties={
                        "collection": record.collection,
                        "text": record.text,
                        "metadata": str(record.metadata),
                    },
                    uuid=record.id,
                    vector=record.vector,
                )

    def search(self, collection: str, vector: list[float], top_k: int) -> list[tuple[VectorRecord, float]]:
        col = self._client.collections.get(CLASS_NAME)
        response = col.query.near_vector(
            near_vector=vector,
            limit=top_k,
            filters=weaviate.classes.query.Filter.by_property("collection").equal(collection),
        )
        hits: list[tuple[VectorRecord, float]] = []
        for obj in response.objects:
            props = obj.properties or {}
            record = VectorRecord(
                id=str(obj.uuid),
                collection=str(props.get("collection", collection)),
                text=str(props.get("text", "")),
                vector=vector,
                metadata={},
            )
            distance = obj.metadata.distance if obj.metadata else 0.0
            score = 1.0 - float(distance or 0.0)
            hits.append((record, score))
        return hits
