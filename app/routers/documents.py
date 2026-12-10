from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy import select

from app.core.db_config import db_dependency
from app.core.dependency import get_document_lifecycle, get_ingestion_pipeline
from app.database.models.models import User
from app.database.ops.document_registry import DocumentRegistry
from app.file_handling.document_lifecycle import DocumentLifecycle
from app.file_handling.file_validation import FileValidationError
from app.ingestion.ingestion_pipeline import IngestionPipeline, NoUsableContentError
from app.schemas.document import (
    DocumentDetailResponse,
    DocumentSummaryResponse,
    DocumentUploadResponse,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

@router.get(
    "",
    response_model=list[DocumentSummaryResponse],
    status_code=status.HTTP_200_OK,
)
async def list_documents(user_id: UUID, db: db_dependency):
    return await DocumentRegistry.list_by_user(db, user_id=user_id)

@router.get(
    "/{doc_id}",
    response_model=DocumentDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def get_document(user_id: UUID, doc_id: UUID, db: db_dependency):
    doc = await DocumentRegistry.get_by_id(db, user_id=user_id, doc_id=doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc

@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_doc(
    user_id: UUID,
    file: UploadFile,
    db: db_dependency,
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
):
    user = (await db.execute(select(User).where(User.id == user_id))).scalars().first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    try:
        return await ingestion.run(user_id=user_id, file=file)
    except FileValidationError as e:
        raise HTTPException(status_code=400, detail=e.message)
    except NoUsableContentError as e:
        raise HTTPException(status_code=422, detail=str(e))

@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    user_id: UUID,
    doc_id: UUID,
    db: db_dependency,
    lifecycle: DocumentLifecycle = Depends(get_document_lifecycle),
):
    doc = await DocumentRegistry.get_by_id(db, user_id=user_id, doc_id=doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    await lifecycle.delete_document(db=db, user_id=user_id, doc_id=doc_id)
