from datetime import datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentUploadResponse(BaseModel):
    status: Literal["ingested", "skipped"]
    document_id: UUID
    filename: str
    chunks_processed: Optional[int] = None
    message: Optional[str] = None


class DocumentSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: UUID = Field(validation_alias="logical_doc_id")
    filename: str
    metadata: Optional[dict[str, Any]] = Field(
        default=None, validation_alias="doc_metadata"
    )
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentSummaryResponse):
    user_id: UUID
