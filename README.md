# Vector Search Platform

Indexing and semantic search with pluggable vector backends.

## Backends

| Backend | Env value | Notes |
|---------|-----------|-------|
| PostgreSQL/pgvector | `pgvector` | default, local docker |
| Pinecone | `pinecone` | needs API key + index |
| Weaviate | `weaviate` | needs cluster URL |

Embeddings:

- `local` — sentence-transformers (no API key)
- `openai` — OpenAI embeddings

## Setup

```bash
cp .env.example .env
docker compose up -d
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8003
```

## API

```bash
curl -X POST http://localhost:8003/index \
  -H "Content-Type: application/json" \
  -d '{"collection": "docs", "text": "Returns are accepted within 30 days."}'

curl -X POST http://localhost:8003/search \
  -H "Content-Type: application/json" \
  -d '{"collection": "docs", "query": "refund window", "top_k": 3}'
```

## Layout

```
app/
  chunking.py
  embeddings.py
  pipeline.py
  stores/
    base.py
    pgvector_store.py
    pinecone_store.py
    weaviate_store.py
```
