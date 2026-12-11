# app/evaluation/ingestion_diagnostics.py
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
    """Configures a dedicated logger with both terminal and optional file output."""
    logger = logging.getLogger("app.ingestion")
    logger.setLevel(level)
    logger.propagate = False  # Prevents duplicate logs from root logger

    # Avoid adding duplicate handlers if instantiated multiple times
    if logger.handlers:
        return logger

    # 1. Terminal Handler (clean formatting for CLI readability)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)

    # 2. File Handler (persistent storage with timestamps & levels)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,  # 5 MB per file
            backupCount=3,             # Keep last 3 log files
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")
        )
        logger.addHandler(file_handler)

    return logger