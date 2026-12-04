import re
from pathlib import Path
from typing import Sequence

from llama_index.core.schema import BaseNode

class MetadataValidationError(Exception):
    pass

class MetadataValidator:
        
    @staticmethod
    def validate_fields(node: BaseNode) -> None:

        metadata = node.metadata

        # Check reserved fields
        conflicts = MetadataContract.RESERVED_FIELDS.intersection(
            metadata
        )

        if conflicts:
            raise MetadataValidationError(
                f"Reserved metadata fields: {conflicts}"
            )

        # Validate required fields
        for field, expected_type in (
            MetadataContract.REQUIRED_FIELDS.items()
        ):

            if field not in metadata:
                raise MetadataValidationError(
                    f"Missing required field: {field}"
                )

            value = metadata[field]

            if not isinstance(value, expected_type):
                raise MetadataValidationError(
                    f"Invalid type for {field}: "
                    f"expected {expected_type.__name__}"
                )

            if isinstance(value, str) and not value.strip():
                raise MetadataValidationError(
                    f"Empty metadata field: {field}"
                )

        # Validate optional fields
        for field, expected_type in (
            MetadataContract.OPTIONAL_FIELDS.items()
        ):

            if field not in metadata:
                continue

            value = metadata[field]

            if not isinstance(value, expected_type):
                raise MetadataValidationError(
                    f"Invalid type for optional field: {field}"
                )

            if isinstance(value, str) and not value.strip():
                raise MetadataValidationError(
                    f"Empty optional field: {field}"
                )
            
    @staticmethod
    def validate_document_type(node: BaseNode) -> None:

        metadata = node.metadata
        document_type = metadata["document_type"]

        if document_type not in MetadataContract.SUPPORTED_DOCUMENT_TYPES:
            raise MetadataValidationError(
                f"Unsupported document type: {document_type}"
            )

        if document_type == ".pdf":

            page_number = metadata.get("page_number")

            if type(page_number) is not int or page_number < 1:
                raise MetadataValidationError(
                    f"Invalid PDF page number: {page_number!r}"
                )
            
    @staticmethod
    def validate_relationship(node: BaseNode, parents: dict[str, BaseNode]) -> None:

        if not node.id_ or not node.id_.strip():
            raise MetadataValidationError(
                "Missing node identity"
            )

        parent = parents.get(node.ref_doc_id)

        if parent is None:
            raise MetadataValidationError(
                f"Invalid parent reference: {node.ref_doc_id!r}"
            )

        fields = [
            "logical_doc_id",
            "source",
            "document_type",
            "topic"
        ]

        if node.metadata["document_type"] == ".pdf":
            fields.append("page_number")

        for field in fields:

            if node.metadata.get(field) != parent.metadata.get(field):
                raise MetadataValidationError(
                    f"Parent metadata mismatch for {field}"
                )
    @classmethod
    def validate_nodes(cls, nodes: Sequence[BaseNode], documents: Sequence[BaseNode]) -> None:
        parents = {
            doc.id_: doc
            for doc in documents
        }

        for node in nodes:

            try:
                cls.validate_fields(node)
                cls.validate_document_type(node)
                cls.validate_relationship(node, parents)

            except MetadataValidationError as e:
                raise MetadataValidationError(
                    f"Node {node.id_}: {e}"
                ) from e

class MetadataContract:

    REQUIRED_FIELDS = {
        "logical_doc_id": str,
        "source": str,
        "document_type": str,
        "topic": str
    }

    OPTIONAL_FIELDS = {
        "section": str,
        "header_path": str
    }

    SUPPORTED_DOCUMENT_TYPES = {
        ".pdf",
        ".txt",
        ".md"
    }

    RESERVED_FIELDS = {
        "document_id",
        "doc_id",
        "ref_doc_id",
        "_node_content",
        "_node_type"
    }

class MetadataNormalizer:

    @staticmethod
    def normalize_heading(value: str) -> str:
        value = re.sub(r"\*\*(.+?)\*\*", r"\1", value)
        value = re.sub(r"__(.+?)__", r"\1", value)
        value = re.sub(r"\s+", " ", value)

        return value.strip()

    @classmethod
    def normalize_header_path(cls, value: str) -> str:
        segments = [
            cls.normalize_heading(segment)
            for segment in value.split("/")
            if segment.strip()
        ]

        segments = [segment for segment in segments if segment]

        if not segments:
            return "/"

        return "/" + "/".join(segments) + "/"

    @classmethod
    def normalize_nodes(cls, nodes: Sequence[BaseNode]):
        for node in nodes:

            if "section" in node.metadata:
                node.metadata["section"] = cls.normalize_heading(
                    node.metadata["section"]
                )

            if "header_path" in node.metadata:
                node.metadata["header_path"] = cls.normalize_header_path(
                    node.metadata["header_path"]
                )

        return nodes


class MetadataBuilder:

    @staticmethod
    def build_common_metadata(
        path: Path,
        document_id: str,
        topic: str
    ) -> dict:
        return {
            "logical_doc_id": document_id,
            "source": path.name,
            "document_type": path.suffix.lower(),
            "topic": topic
        }

    @staticmethod
    def enrich_section_metadata(nodes: Sequence[BaseNode]):
        for node in nodes:
            match = re.match(
                r"^#{1,6}[ \t]+(.+)$",
                node.get_content().lstrip(),
                re.MULTILINE
            )

            if match:
                node.metadata["section"] = match.group(1).strip()

        return nodes