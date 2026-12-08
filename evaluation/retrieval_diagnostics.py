import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Sequence

from llama_index.core.schema import NodeWithScore


def setup_retrieval_logger(
    level: int = logging.INFO,
    console_level: int | None = None,
    file_level: int | None = None,
    log_file: Path | None = Path("logs/retrieval.log"),
) -> logging.Logger:
    """Configures a dedicated retrieval logger with terminal and optional rotating file output."""
    logger = logging.getLogger("app.retrieval")
    logger.setLevel(level)
    logger.propagate = False

    c_level = console_level if console_level is not None else level
    f_level = file_level if file_level is not None else level

    # Update existing handlers if re-configured at runtime
    if logger.handlers:
        for handler in logger.handlers:
            if isinstance(handler, RotatingFileHandler):
                handler.setLevel(f_level)
            else:
                handler.setLevel(c_level)
        return logger

    # 1. Terminal Handler (clean CLI output without timestamp clutter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(c_level)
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
        file_handler.setLevel(f_level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")
        )
        logger.addHandler(file_handler)

    return logger


class RetrievalDiagnostics:
    """Routes structured retrieval pipeline diagnostics to appropriate logging levels."""

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger("app.retrieval")

    @property
    def is_debug(self) -> bool:
        return self.logger.isEnabledFor(logging.DEBUG)

    def stage(self, title: str) -> None:
        self.logger.info("\n--- %s ---", title.upper())

    def report_memory_loaded(self, message_count: int) -> None:
        self.logger.info("Loaded %d messages into memory.\n", message_count)

    def report_rewrite(
        self,
        original_query: str,
        rewritten_query: str,
        duration: float,
        fell_back: bool = False,
    ) -> None:
        if fell_back:
            self.logger.warning(
                "Query rewriting returned empty content. Falling back to original query."
            )

        self.logger.info("Rewriting Time: %.2fs", duration)
        self.logger.info("REWRITTEN QUERY: %s\n", rewritten_query)
        self.logger.debug("Original query: %s", original_query)

    def report_retrieval(
        self,
        nodes: Sequence[NodeWithScore],
        duration: float,
    ) -> None:
        self.logger.info(
            "Retrieval Time: %.2fs | Retrieved chunks: %d",
            duration,
            len(nodes),
        )
        if not nodes:
            self.logger.warning("Hybrid retriever returned 0 chunks.")
            return

        self._log_node_rankings("NORERANK", nodes)

    def report_rerank(
        self,
        nodes: Sequence[NodeWithScore],
        duration: float,
    ) -> None:
        self.logger.info(
            "Reranking Time: %.2fs | Reranked chunks: %d",
            duration,
            len(nodes),
        )
        self._log_node_rankings("RERANK", nodes)

    def report_synthesis(self, duration: float) -> None:
        self.logger.info("Response Time: %.2fs", duration)

    def report_query_summary(self, total_duration: float) -> None:
        self.logger.info("Total Time: %.2fs\n", total_duration)

    def _log_node_rankings(
        self,
        stage_name: str,
        nodes: Sequence[NodeWithScore],
        preview_chars: int = 200,
    ) -> None:
        """Logs per-node scores, metadata, and text previews at DEBUG level."""
        if not self.is_debug:
            return

        lines = [f"\n===== {stage_name} ====="]
        for rank, node_with_score in enumerate(nodes, start=1):
            node = node_with_score.node
            doc_id = node.metadata.get("page_number", "N/A")
            snippet = node.text[:preview_chars].replace("\n", " ")
            lines.append(
                f"Rank: {rank} | Score: {node_with_score.score} | Page No: {doc_id}\n"
                f"Text: {snippet}\n"
            )

        self.logger.debug("\n".join(lines))