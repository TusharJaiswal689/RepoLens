from typing import Literal
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User query string")


class ChatResponse(BaseModel):
    query: str
    rewritten_query: str
    answer: str
    contexts: list[str]
    latency: float


class DocumentIngestResponse(BaseModel):
    document_id: str
    filename: str
    status: Literal["ingested", "skipped"]
    chunks_processed: int
    lifecycle_summary: dict[str, int]


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    file_hash: str | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted: bool