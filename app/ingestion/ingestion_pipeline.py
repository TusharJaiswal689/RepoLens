import hashlib
import logging
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter, MarkdownNodeParser
from llama_index.core.ingestion import (
    IngestionPipeline as LlamaIngestionPipeline,
    IngestionCache,
    DocstoreStrategy,
)
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

from app.core.dependency import Dependencies
from app.core.config import FILE_PATH, CACHE_PATH
from app.file_handling.file_validation import FileValidation, FileValidationError
from app.ingestion.doc_loader import DocumentLoader
from app.ingestion.chunking import DocumentChunker
from app.file_handling.metadata import MetadataValidationError
from app.database.ops.document_registry import DocumentRegistry
from app.file_handling.document_lifecycle import DocumentLifecycle
from app.evaluation.ingestion_diagnostics import (
    IngestionDiagnostics,
    setup_ingestion_logger,
)

logger = logging.getLogger("app.ingestion")


class NoUsableContentError(Exception):
    pass


class IngestionPipeline:

    def __init__(self, diagnostics: IngestionDiagnostics | None = None):
        self.diagnostics = diagnostics or IngestionDiagnostics(logger=logger)

        validator = FileValidation()
        self.file_path = validator.validate_file(FILE_PATH)
        self.document_id = DocumentLoader.get_document_id(self.file_path)

        self.chunk_size = 250
        self.chunk_overlap = 50
        self.current_hash = None

        self.embed_model = Dependencies.get_embed_model()
        self.vector_store = Dependencies.get_vector_store()
        self.docstore = Dependencies.get_docstore()
        self.lifecycle = DocumentLifecycle(self.vector_store, self.docstore)

        self.index = self.return_unchanged_index()
        if self.index is not None:
            self.diagnostics.stage("Ingestion skipped")
            return

        self.diagnostics.stage("Initializing the pipeline")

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

        self.cache = self.get_cache()

        documents = self.loader()
        self.index = self.ingest(documents)

        self.diagnostics.stage("Ingestion completed")

    # ====== STATICMETHODS ======

    @staticmethod
    def get_cache() -> IngestionCache:
        if CACHE_PATH.exists() and CACHE_PATH.stat().st_size > 0:
            return IngestionCache.from_persist_path(persist_path=str(CACHE_PATH))
        return IngestionCache()

    @staticmethod
    def clean_pdf(text: str) -> str:
        logger.debug("Cleaning PDF text")
        return text.strip()

    @staticmethod
    def get_current_hash(file_path: Path) -> str:
        logger.debug("Calculating SHA-256 hash for %s", file_path)
        content = file_path.read_bytes()
        return hashlib.sha256(content).hexdigest()

    # ====== INGESTION PIPELINE ======

    def get_existing_nodes(self) -> list[str]:
        filters = MetadataFilters(
            filters=[
                ExactMatchFilter(
                    key="logical_doc_id",
                    value=self.document_id,
                )
            ]
        )
        nodes = self.vector_store.get_nodes(filters=filters)
        return [node.node_id for node in nodes]

    def return_unchanged_index(self):
        self.current_hash = self.get_current_hash(self.file_path)
        stored_hash = DocumentRegistry.get_hash(self.document_id)
        existing_nodes = self.get_existing_nodes()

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

    def get_stale_parent_ids(self, documents) -> set[str]:
        existing_ids = self.lifecycle.get_existing_parent_ids(self.document_id)
        incoming_ids = {doc.id_ for doc in documents}
        return existing_ids - incoming_ids

    def loader(self):
        self.diagnostics.stage("Loading document")

        topic = input(f"Topic for {self.file_path.name}: ")

        loader = DocumentLoader()
        documents = loader.load_documents(self.file_path, topic)

        usable_documents = []
        skipped_units = []

        for i, doc in enumerate(documents, start=1):
            unit_number = doc.metadata.get("page_number", i)
            doc.id_ = f"{self.document_id}:{unit_number}"

            if doc.metadata["document_type"] == ".pdf":
                doc.set_content(self.clean_pdf(doc.text))

            if doc.text.strip():
                usable_documents.append(doc)
            else:
                skipped_units.append(unit_number)

        self.diagnostics.report_extraction(
            file_path=self.file_path,
            total_docs=len(documents),
            usable_docs=usable_documents,
            skipped_units=skipped_units,
        )

        if not usable_documents:
            raise NoUsableContentError(
                f"No usable text found in {self.file_path.name}"
            )

        self.diagnostics.stage("Document loaded")
        return usable_documents

    def ingest(self, documents):
        self.diagnostics.stage("Executing ingestion pipeline")

        pipeline = LlamaIngestionPipeline(
            transformations=[
                self.splitter,
                self.embed_model,
            ],
            vector_store=self.vector_store,
            docstore=self.docstore,
            cache=self.cache,
            docstore_strategy=DocstoreStrategy.UPSERTS,
        )

        changes = self.lifecycle.classify_document_units(
            self.document_id,
            documents,
        )
        stale_parent_ids = changes["removed"]

        nodes = pipeline.run(
            documents=documents,
            show_progress=self.diagnostics.is_info,
        )
        self.lifecycle.delete_parent_units(stale_parent_ids)

        self.diagnostics.report_embedding_sample(nodes)
        self.diagnostics.report_chunking(
            nodes=nodes,
            structure_aware=self.splitter.structure_aware,
            chunk_size=self.chunk_size,
        )

        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        pipeline.cache.persist(persist_path=str(CACHE_PATH))

        DocumentRegistry.save_hash(
            self.document_id,
            self.current_hash,
        )

        self.diagnostics.report_lifecycle_summary(
            changes=changes,
            processed_chunk_count=len(nodes),
        )

        return Dependencies.get_index(
            vector_store=self.vector_store,
            embed_model=self.embed_model,
        )


if __name__ == "__main__":
    # Switch between logging.INFO (summaries), logging.DEBUG (full inspection), or logging.WARNING (quiet)
    ingestion_logger = setup_ingestion_logger(
        level=logging.INFO,
        log_file=Path("logs/ingestion.log"),
    )

    try:
        diagnostics = IngestionDiagnostics(logger=ingestion_logger)
        ingestion = IngestionPipeline(diagnostics=diagnostics)

    except FileValidationError as e:
        ingestion_logger.error(
            "File validation failed [%s]: %s", e.code.value, e.message
        )
        raise SystemExit(1)

    except FileNotFoundError as e:
        ingestion_logger.error("File error: %s", e)
        raise SystemExit(1)

    except PermissionError as e:
        ingestion_logger.error("Permission error: %s", e)
        raise SystemExit(1)

    except NoUsableContentError as e:
        ingestion_logger.error("Content validation failed: %s", e)
        raise SystemExit(1)

    except MetadataValidationError as e:
        ingestion_logger.error("Metadata validation failed: %s", e)
        raise SystemExit(1)

    except Exception as e:
        ingestion_logger.exception(
            "Ingestion failed [%s]: %s", type(e).__name__, e
        )
        raise SystemExit(1)