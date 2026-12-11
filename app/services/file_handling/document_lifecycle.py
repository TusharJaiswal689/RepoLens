import logging
from uuid import UUID
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.ops.document_registry import DocumentRegistry

logger = logging.getLogger("app.lifecycle")


class DocumentLifecycle:
    def __init__(self, vector_store, docstore):
        self.vector_store = vector_store
        self.docstore = docstore

    async def get_existing_parent_ids(
        self, user_id: UUID, logical_doc_id: str
    ) -> set[str]:
        filters = MetadataFilters(
            filters=[
                ExactMatchFilter(key="user_id", value=str(user_id)),
                ExactMatchFilter(key="logical_doc_id", value=logical_doc_id),
            ]
        )

        nodes = await self.vector_store.aget_nodes(filters=filters)

        return {
            node.ref_doc_id
            for node in nodes
            if node.ref_doc_id is not None
        }

    async def delete_parent_units(self, parent_ids: set[str]) -> None:
        for parent_id in sorted(parent_ids):
            await self.vector_store.adelete(parent_id)
            await self.docstore.adelete_document(
                parent_id,
                raise_error=False,
            )
            logger.info("Removed document unit: %s", parent_id)

    async def delete_document(
        self, db: AsyncSession, user_id: UUID, doc_id: UUID
    ) -> None:
        logical_doc_id = str(doc_id)

        # 1. Delete from vector store & docstore first
        parent_ids = await self.get_existing_parent_ids(user_id, logical_doc_id)
        await self.delete_parent_units(parent_ids)

        # 2. Delete from SQLAlchemy `documents` table last
        await DocumentRegistry.delete(db, user_id=user_id, doc_id=doc_id)
        logger.info("Deleted logical document: %s for user %s", logical_doc_id, user_id)

    async def classify_document_units(
        self, user_id: UUID, logical_doc_id: str, documents
    ) -> dict[str, set[str]]:
        existing_ids = await self.get_existing_parent_ids(user_id, logical_doc_id)
        incoming_ids = {doc.id_ for doc in documents}

        inserted = incoming_ids - existing_ids
        removed = existing_ids - incoming_ids

        modified = set()
        unchanged = set()

        for doc in documents:
            if doc.id_ not in existing_ids:
                continue

            stored_hash = await self.docstore.aget_document_hash(doc.id_)

            if stored_hash == doc.hash:
                unchanged.add(doc.id_)
            else:
                modified.add(doc.id_)

        return {
            "inserted": inserted,
            "modified": modified,
            "unchanged": unchanged,
            "removed": removed,
        }
