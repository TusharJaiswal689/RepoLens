from contextlib import asynccontextmanager
from uuid import UUID
import logging

from fastapi import Depends, FastAPI, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from evaluation.ingestion_diagnostics import setup_ingestion_logger
from evaluation.retrieval_diagnostics import setup_retrieval_logger
from app.core.db_config import Base, db_dependency, engine
from app.core.dependency import (
    Dependencies,
    get_document_lifecycle,
    get_ingestion_pipeline,
    get_retrieval_pipeline,
)
from app.database.models.models import User
from app.database.ops.document_registry import DocumentRegistry
from app.file_handling.document_lifecycle import DocumentLifecycle
from app.file_handling.file_validation import FileValidationError
from app.ingestion.ingestion_pipeline import IngestionPipeline, NoUsableContentError
from app.retriever.retrieval_pipeline import RetrievalPipeline


# ====== REQUEST / RESPONSE SCHEMAS ======
class UserCreateRequest(BaseModel):
    username: str


class ChatRequest(BaseModel):
    query: str


# ====== LIFESPAN ======
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    setup_ingestion_logger(level=logging.INFO)
    setup_retrieval_logger(level=logging.INFO)

    app.state.llm_client = Dependencies.get_gen_model()
    app.state.embed_model = Dependencies.get_embed_model()
    app.state.reranker = Dependencies.get_reranker()
    app.state.rewriter_model = Dependencies.get_rewriter_model()
    app.state.vector_store = Dependencies.get_vector_store()
    app.state.docstore = Dependencies.get_docstore()

    yield

    await engine.dispose()


app = FastAPI(lifespan=lifespan)


# ====== USER ENDPOINTS (Temporary until Auth Module) ======
@app.post("/users", status_code=status.HTTP_201_CREATED)
async def create_user(payload: UserCreateRequest, db: db_dependency):
    new_user = User(username=payload.username.strip())
    db.add(new_user)
    try:
        await db.commit()
        await db.refresh(new_user)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{payload.username}' already exists.",
        )

    return {"user_id": new_user.id, "username": new_user.username}


@app.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: UUID,
    db: db_dependency,
    lifecycle: DocumentLifecycle = Depends(get_document_lifecycle),
):
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalars().first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    # 1. Clean up all LlamaIndex vectors & docstore entries for this user's documents first
    user_docs = await DocumentRegistry.list_by_user(db, user_id=user_id)
    for doc in user_docs:
        parent_ids = await lifecycle.get_existing_parent_ids(user_id, str(doc.id))
        await lifecycle.delete_parent_units(parent_ids)

    # 2. Delete User -> Postgres ON DELETE CASCADE wipes `documents` & `conversations`
    await db.delete(user)
    await db.commit()


# ====== DOCUMENT ENDPOINTS ======
@app.post("/documents", status_code=status.HTTP_201_CREATED)
async def upload_doc(
    user_id: UUID,
    file: UploadFile,
    db: db_dependency,
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
):
    # Ensure user exists before ingesting
    user = (await db.execute(select(User).where(User.id == user_id))).scalars().first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    try:
        return await ingestion.run(user_id=user_id, file=file)
    except FileValidationError as e:
        raise HTTPException(status_code=400, detail=e.message)
    except NoUsableContentError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/documents", status_code=status.HTTP_200_OK)
async def list_documents(user_id: UUID, db: db_dependency):
    docs = await DocumentRegistry.list_by_user(db, user_id=user_id)
    return [
        {
            "document_id": doc.logical_doc_id,
            "filename": doc.filename,
            "metadata": doc.doc_metadata,
            "created_at": doc.created_at,
            "updated_at": doc.updated_at,
        }
        for doc in docs
    ]


@app.get("/documents/{doc_id}", status_code=status.HTTP_200_OK)
async def get_document(user_id: UUID, doc_id: UUID, db: db_dependency):
    doc = await DocumentRegistry.get_by_id(db, user_id=user_id, doc_id=doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {
        "document_id": doc.logical_doc_id,
        "user_id": doc.user_id,
        "filename": doc.filename,
        "metadata": doc.doc_metadata,
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
    }


@app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    user_id: UUID,
    doc_id: UUID,
    db: db_dependency,
    lifecycle: DocumentLifecycle = Depends(get_document_lifecycle),
):
    doc = await DocumentRegistry.get_by_id(db, user_id=user_id, doc_id=doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Deletes LlamaIndex vectors + docstore units first, then SQLAlchemy `Document` row
    await lifecycle.delete_document(db=db, user_id=user_id, doc_id=doc_id)


# ====== CHAT ENDPOINT ======
@app.post("/chat", status_code=status.HTTP_200_OK)
async def chat(
    user_id: UUID,
    payload: ChatRequest,
    retriever: RetrievalPipeline = Depends(get_retrieval_pipeline),
):
    try:
        return await retriever.run(user_id=user_id, query=payload.query)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
