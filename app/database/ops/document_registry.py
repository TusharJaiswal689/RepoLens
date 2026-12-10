from typing import Any
from uuid import UUID
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.models import Document


class DocumentRegistry:
    @staticmethod
    async def get_by_user_and_filename(
        db: AsyncSession, user_id: UUID, filename: str
    ) -> Document | None:
        stmt = select(Document).where(
            Document.user_id == user_id,
            Document.filename == filename,
        )
        result = await db.execute(stmt)
        return result.scalars().first()

    @staticmethod
    async def get_by_id(
        db: AsyncSession, user_id: UUID, doc_id: UUID
    ) -> Document | None:
        stmt = select(Document).where(
            Document.logical_doc_id == doc_id,
            Document.user_id == user_id,
        )
        result = await db.execute(stmt)
        return result.scalars().first()

    @staticmethod
    async def get_hash(db: AsyncSession, user_id: UUID, doc_id: UUID) -> str | None:
        doc = await DocumentRegistry.get_by_id(db, user_id=user_id, doc_id=doc_id)
        if doc and doc.doc_metadata:
            return doc.doc_metadata.get("file_hash")
        return None

    @staticmethod
    async def upsert_document(
        db: AsyncSession,
        doc_id: UUID,
        user_id: UUID,
        filename: str,
        file_hash: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Document:
        merged_metadata = {**(extra_metadata or {}), "file_hash": file_hash}

        doc = Document(
            logical_doc_id=doc_id,
            user_id=user_id,
            filename=filename,
            file_hash=file_hash,
            doc_metadata=merged_metadata,
        )
        saved_doc = await db.merge(doc)
        await db.commit()
        await db.refresh(saved_doc)
        return saved_doc


    @staticmethod
    async def delete(db: AsyncSession, user_id: UUID, doc_id: UUID) -> None:
        stmt = delete(Document).where(
            Document.logical_doc_id == doc_id,
            Document.user_id == user_id,
        )
        await db.execute(stmt)
        await db.commit()
        
    @staticmethod
    async def list_by_user(db: AsyncSession, user_id: UUID) -> list[Document]:
        stmt = (
            select(Document)
            .where(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
        )
        result = await db.execute(stmt)
        return list(result.scalars().all())