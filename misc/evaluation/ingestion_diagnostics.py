import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Sequence

from llama_index.core.schema import BaseNode, Document, MetadataMode
from misc.evaluation.chunking_diagnostics import chunking_diagnostics


def setup_ingestion_logger(
    level: int = logging.INFO,
    log_file: Path | None = Path("logs/ingestion.log"),
) -> logging.Logger:
    """Configures a dedicated logger with terminal and optional rotating file output."""
    logger = logging.getLogger("app.ingestion")
    logger.setLevel(level)
    logger.propagate = False

    # Update existing handlers if re-configured at runtime
    if logger.handlers:
        for handler in logger.handlers:
            handler.setLevel(level)
        return logger

    # 1. Terminal Handler (clean output without timestamp clutter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)

    # 2. File Handler (persistent audit trail with timestamps and severity levels)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,  # 5 MB per file
            backupCount=3,             # Keep last 3 rotated logs
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")
        )
        logger.addHandler(file_handler)

    return logger


class IngestionDiagnostics:
    """Routes structured pipeline diagnostics to appropriate logging levels."""

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger("app.ingestion")

    @property
    def is_debug(self) -> bool:
        return self.logger.isEnabledFor(logging.DEBUG)

    @property
    def is_info(self) -> bool:
        return self.logger.isEnabledFor(logging.INFO)

    def stage(self, title: str) -> None:
        self.logger.info("\n--- %s ---", title.upper())

    def report_index_check(
        self,
        current_hash: str,
        stored_hash: str | None,
        existing_node_count: int,
        is_unchanged: bool,
    ) -> None:
        self.stage("Checking for changes in index")
        self.logger.info(
            "Hashes match: %s | Existing vector nodes: %d",
            current_hash == stored_hash,
            existing_node_count,
        )
        self.logger.debug("Current hash: %s", current_hash)
        self.logger.debug("Stored hash:  %s", stored_hash)

        if is_unchanged:
            self.logger.info("Documents unchanged. Skipping ingestion.\n")

    def report_extraction(
        self,
        file_path: Path,
        total_docs: int,
        usable_docs: Sequence[Document],
        skipped_units: Sequence[Any],
    ) -> None:
        total_chars = sum(len(doc.text) for doc in usable_docs)

        self.logger.info(
            "\n--- EXTRACTION SUMMARY ---\n"
            "Source: %s\n"
            "Extracted units: %d\n"
            "Usable units: %d\n"
            "Skipped units: %d\n"
            "Extracted characters: %d",
            file_path.name,
            total_docs,
            len(usable_docs),
            len(skipped_units),
            total_chars,
        )

        if skipped_units:
            self.logger.warning("Skipped unit numbers: %s", list(skipped_units))

        if self.is_debug:
            for doc in usable_docs:
                self.logger.debug(
                    "\n[Document ID: %s]\nMetadata: %s\n%s",
                    doc.id_,
                    doc.metadata,
                    doc.text,
                )

    def report_embedding_sample(self, nodes: Sequence[BaseNode]) -> None:
        if not nodes or not self.is_debug:
            return

        node = nodes[0]
        embedding_content = node.get_content(metadata_mode=MetadataMode.EMBED)

        self.logger.debug(
            "\n--- EMBEDDING INPUT DIAGNOSTICS ---\n"
            "Node ID: %s\n"
            "Metadata: %s\n"
            "Metadata keys: %s\n"
            "Excluded from embedding: %s\n"
            "Excluded from LLM: %s\n"
            "Embedding dimensions: %d\n"
            "--- CONTENT USED FOR EMBEDDING ---\n%s",
            node.node_id,
            node.metadata,
            list(node.metadata.keys()),
            node.excluded_embed_metadata_keys,
            node.excluded_llm_metadata_keys,
            len(node.embedding or []),
            embedding_content,
        )

    def report_chunking(
        self,
        nodes: Sequence[BaseNode],
        structure_aware: bool,
        chunk_size: int,
        sample_size: int = 2,
    ) -> None:
        if not self.is_debug:
            return

        chunking_diagnostics(
            nodes=nodes,
            strategy=(
                "Format-specific chunking"
                if structure_aware
                else "SentenceSplitter"
            ),
            chunk_size=chunk_size,
            sample_size=sample_size,
        )

    def report_lifecycle_summary(
        self,
        changes: dict[str, Sequence[Any]],
        processed_chunk_count: int,
    ) -> None:
        lines = [
            "\nDOCUMENT LIFECYCLE SUMMARY",
            "-" * 30,
        ]
        for category, parent_ids in changes.items():
            lines.append(f"{category.capitalize()} units: {len(parent_ids)}")
        lines.append(f"Processed chunks: {processed_chunk_count}")
        lines.append("-" * 30)

        self.logger.info("\n".join(lines))