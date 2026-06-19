import json
import uuid

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings
from app.stores.base import VectorRecord, VectorStore

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS vectors (
    id TEXT PRIMARY KEY,
    collection TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector({dimensions}) NOT NULL
);

CREATE INDEX IF NOT EXISTS vectors_collection_idx ON vectors(collection);
"""


class PgVectorStore(VectorStore):
    def __init__(self) -> None:
        self._dimensions: int | None = None

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(settings.database_url)
        register_vector(conn)
        return conn

    def ensure_collection(self, collection: str, dimensions: int) -> None:
        self._dimensions = dimensions
        with self._connect() as conn:
            conn.execute(_SCHEMA.format(dimensions=dimensions))
            conn.commit()

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        if self._dimensions is None:
            self.ensure_collection(records[0].collection, len(records[0].vector))

        with self._connect() as conn:
            for record in records:
                conn.execute(
                    """
                    INSERT INTO vectors (id, collection, content, metadata, embedding)
                    VALUES (%s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (id) DO UPDATE
                    SET content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        record.id,
                        record.collection,
                        record.text,
                        json.dumps(record.metadata),
                        record.vector,
                    ),
                )
            conn.commit()

    def search(self, collection: str, vector: list[float], top_k: int) -> list[tuple[VectorRecord, float]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, collection, content, metadata::text,
                       1 - (embedding <=> %s::vector) AS score
                FROM vectors
                WHERE collection = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vector, collection, vector, top_k),
            ).fetchall()

        hits: list[tuple[VectorRecord, float]] = []
        for row in rows:
            record = VectorRecord(
                id=row[0],
                collection=row[1],
                text=row[2],
                vector=vector,
                metadata=json.loads(row[3]),
            )
            hits.append((record, float(row[4])))
        return hits
