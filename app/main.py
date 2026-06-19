from fastapi import FastAPI, HTTPException

from app.models import IndexRequest, IndexResponse, SearchRequest, SearchResponse
from app.pipeline import index_document, search_collection

app = FastAPI(title="Vector Search Platform")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index", response_model=IndexResponse)
def index_route(body: IndexRequest):
    try:
        return index_document(body)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/search", response_model=SearchResponse)
def search_route(body: SearchRequest):
    try:
        return search_collection(body)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
