from dataclasses import dataclass


@dataclass
class VectorRecord:
    id: str
    collection: str
    text: str
    vector: list[float]
    metadata: dict[str, str]


class VectorStore:
    def ensure_collection(self, collection: str, dimensions: int) -> None:
        raise NotImplementedError

    def upsert(self, records: list[VectorRecord]) -> None:
        raise NotImplementedError

    def search(self, collection: str, vector: list[float], top_k: int) -> list[tuple[VectorRecord, float]]:
        raise NotImplementedError
