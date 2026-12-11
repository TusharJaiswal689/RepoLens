import asyncio
import hashlib
import logging
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import UploadFile
from llama_index.core.ingestion import (
    DocstoreStrategy,
    IngestionPipeline as LlamaIngestionPipeline,
)
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependency import Dependencies
from app.database.ops.document_registry import DocumentRegistry
from app.services.file_handling.document_lifecycle import DocumentLifecycle
from app.services.file_handling.file_validation import FileValidation
from app.services.ingestion.chunking import DocumentChunker
from app.services.ingestion.doc_loader import DocumentLoader
from misc.evaluation.ingestion_diagnostics import IngestionDiagnostics

logger = logging.getLogger("app.ingestion")

class NoUsableContentError(Exception):
    pass

class IngestionPipeline:
    def __init__(
        self,
        db: AsyncSession,
        embed_model,
        vector_store,
        docstore,
        diagnostics: IngestionDiagnostics | None = None,
    ):
        self.db = db
        self.embed_model = embed_model
        self.vector_store = vector_store
        self.docstore = docstore

        self.diagnostics = diagnostics or IngestionDiagnostics(logger=logger)
        self.validator = FileValidation()
        self.lifecycle = DocumentLifecycle(self.vector_store, self.docstore)

        self.chunk_size = 250
        self.chunk_overlap = 50
        self.current_hash: str | None = None
        self.document_id: str | None = None

        self.splitter = DocumentChunker(
            sentence_splitter=SentenceSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                include_metadata=True,
            ),
            markdown_parser=MarkdownNodeParser(
                include_metadata=True,
            ),
            structure_aware=True,
        )

    @staticmethod
    def clean_pdf(text: str) -> str:
        logger.debug("Cleaning PDF text")
        return text.strip()

    @staticmethod
    async def save_to_temp_and_hash(file: UploadFile, suffix: str) -> tuple[Path, str]:
        """Streams UploadFile to disk in 1MB chunks while computing SHA-256 hash."""
        hasher = hashlib.sha256()
        await file.seek(0)

        # Close file handle immediately after writing so Windows allows subsequent reads/unlink
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await file.read(1024 * 1024):
                hasher.update(chunk)
                tmp.write(chunk)

        return tmp_path, hasher.hexdigest()

    # ====== INGESTION PIPELINE ======
    async def run(self, user_id: UUID, file: UploadFile) -> dict:
        safe_filename = Path(file.filename or "upload").name
        suffix = Path(safe_filename).suffix.lower()

        tmp_path, self.current_hash = await self.save_to_temp_and_hash(file, suffix)

        try:
            # 1. Validate actual file on disk (checks size, extension, magic bytes/UTF-8)
            self.validator.validate_file(tmp_path)

            # 2. Look up existing document for this user + filename, or assign new UUID
            existing_doc = await DocumentRegistry.get_by_user_and_filename(
                self.db, user_id=user_id, filename=safe_filename
            )
            doc_uuid = existing_doc.logical_doc_id if existing_doc else uuid4()
            self.document_id = str(doc_uuid)

            stored_hash = (
                existing_doc.doc_metadata.get("file_hash")
                if existing_doc and existing_doc.doc_metadata
                else None
            )

            existing_index = await self.return_unchanged_index(
                user_id=user_id,
                stored_hash=stored_hash,
            )
            if existing_index is not None:
                self.diagnostics.stage("Ingestion skipped")
                return {
                    "status": "skipped",
                    "document_id": self.document_id,
                    "filename": safe_filename,
                    "message": "Document unchanged; existing index reused.",
                }

            self.diagnostics.stage("Initializing the pipeline")
            documents = await self.loader(
                user_id=user_id,
                tmp_path=tmp_path,
                original_filename=safe_filename,
            )
            chunk_count = await self.ingest(
                user_id=user_id,
                doc_uuid=doc_uuid,
                filename=safe_filename,
                documents=documents,
            )
            self.diagnostics.stage("Ingestion completed")

            return {
                "status": "ingested",
                "document_id": self.document_id,
                "filename": safe_filename,
                "chunks_processed": chunk_count,
            }
        finally:
            tmp_path.unlink(missing_ok=True)

    async def get_existing_nodes(self, user_id: UUID) -> list[str]:
        filters = MetadataFilters(
            filters=[
                ExactMatchFilter(key="user_id", value=str(user_id)),
                ExactMatchFilter(key="logical_doc_id", value=self.document_id),
            ]
        )
        nodes = await self.vector_store.aget_nodes(filters=filters)
        return [node.node_id for node in nodes]

    async def return_unchanged_index(self, user_id: UUID, stored_hash: str | None):
        existing_nodes = await self.get_existing_nodes(user_id)
        is_unchanged = bool(existing_nodes and self.current_hash == stored_hash)

        self.diagnostics.report_index_check(
            current_hash=self.current_hash,
            stored_hash=stored_hash,
            existing_node_count=len(existing_nodes),
            is_unchanged=is_unchanged,
        )

        if is_unchanged:
            return Dependencies.get_index(
                vector_store=self.vector_store,
                embed_model=self.embed_model,
            )
        return None

    async def loader(
        self, user_id: UUID, tmp_path: Path, original_filename: str
    ):
        self.diagnostics.stage("Loading document")

        loader = DocumentLoader()
        documents = await asyncio.to_thread(
            loader.load_documents, tmp_path, original_filename
        )

        usable_documents = []
        skipped_units = []

        for i, doc in enumerate(documents, start=1):
            unit_number = doc.metadata.get("page_number", i)
            doc.id_ = f"{self.document_id}:{unit_number}"

            # Override logical_doc_id with UUID & add user_id (avoiding RESERVED_FIELDS like 'doc_id')
            doc.metadata["logical_doc_id"] = self.document_id
            doc.metadata["user_id"] = str(user_id)

            if doc.metadata.get("document_type") == ".pdf":
                doc.set_content(self.clean_pdf(doc.text))

            if doc.text.strip():
                usable_documents.append(doc)
            else:
                skipped_units.append(unit_number)

        self.diagnostics.report_extraction(
            file_path=Path(original_filename),
            total_docs=len(documents),
            usable_docs=usable_documents,
            skipped_units=skipped_units,
        )

        if not usable_documents:
            raise NoUsableContentError(f"No usable text found in {original_filename}")

        self.diagnostics.stage("Document loaded")
        return usable_documents

    async def ingest(
        self,
        user_id: UUID,
        doc_uuid: UUID,
        filename: str,
        documents,
    ) -> int:
        self.diagnostics.stage("Executing ingestion pipeline")

        pipeline = LlamaIngestionPipeline(
            transformations=[
                self.splitter,
                self.embed_model,
            ],
            vector_store=self.vector_store,
            docstore=self.docstore,
            docstore_strategy=DocstoreStrategy.UPSERTS,
        )

        changes = await self.lifecycle.classify_document_units(
            user_id,
            self.document_id,
            documents,
        )
        stale_parent_ids = changes["removed"]

        nodes = await pipeline.arun(
            documents=documents,
            show_progress=self.diagnostics.is_info,
        )

        if stale_parent_ids:
            await self.lifecycle.delete_parent_units(stale_parent_ids)

        self.diagnostics.report_embedding_sample(nodes)
        self.diagnostics.report_chunking(
            nodes=nodes,
            structure_aware=self.splitter.structure_aware,
            chunk_size=self.chunk_size,
        )

        await DocumentRegistry.upsert_document(
            db=self.db,
            doc_id=doc_uuid,
            user_id=user_id,
            filename=filename,
            file_hash=self.current_hash,
        )

        self.diagnostics.report_lifecycle_summary(
            changes=changes,
            processed_chunk_count=len(nodes),
        )

        return len(nodes)
