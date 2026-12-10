from typing import Literal
from pydantic import BaseModel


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