from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from app.core.db_config import db_dependency
from app.core.dependency import (
    CurrentUser,
    get_document_lifecycle,
    get_ingestion_pipeline,
)
from app.database.ops.document_registry import DocumentRegistry
from app.services.file_handling.document_lifecycle import DocumentLifecycle
from app.services.file_handling.file_validation import FileValidationError
from app.services.ingestion.ingestion_pipeline import IngestionPipeline, NoUsableContentError
from app.schemas.document import (
    DocumentDetailResponse,
    DocumentSummaryResponse,
    DocumentUploadResponse,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_doc(
    file: UploadFile,
    current_user: CurrentUser,
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
):
    try:
        return await ingestion.run(user_id=current_user.id, file=file)
    except FileValidationError as e:
        raise HTTPException(status_code=400, detail=e.message)
    except NoUsableContentError as e:
        raise HTTPException(status_code=422, detail=str(e))

@router.get(
    "",
    response_model=list[DocumentSummaryResponse],
    status_code=status.HTTP_200_OK,
)
async def list_documents(current_user: CurrentUser, db: db_dependency):
    return await DocumentRegistry.list_by_user(db, user_id=current_user.id)

@router.get(
    "/{doc_id}",
    response_model=DocumentDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def get_document(doc_id: UUID, current_user: CurrentUser, db: db_dependency):
    doc = await DocumentRegistry.get_by_id(db, user_id=current_user.id, doc_id=doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc

@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    doc_id: UUID,
    current_user: CurrentUser,
    db: db_dependency,
    lifecycle: DocumentLifecycle = Depends(get_document_lifecycle),
):
    doc = await DocumentRegistry.get_by_id(db, user_id=current_user.id, doc_id=doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    await lifecycle.delete_document(db=db, user_id=current_user.id, doc_id=doc_id)
