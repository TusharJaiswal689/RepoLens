import pytest
from llama_index.core import Document
from llama_index.core.schema import TextNode, NodeRelationship

from app.services.file_handling.metadata import (
    MetadataValidator,
    MetadataValidationError,
)


@pytest.fixture
def document_and_node():
    document = Document(
        id_="employee.pdf:1",
        text="Employees receive annual salary revisions.",
        metadata={
            "logical_doc_id": "employee.pdf",
            "source": "employee.pdf",
            "document_type": ".pdf",
            "topic": "HR",
            "page_number": 1,
        },
    )
    node = TextNode(
        text=document.text,
        metadata=document.metadata.copy(),
        relationships={
            NodeRelationship.SOURCE: document.as_related_node_info()
        },
    )
    return document, node


def test_valid_metadata(document_and_node):
    document, node = document_and_node
    MetadataValidator.validate_nodes([node], [document])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("logical_doc_id", None),
        ("topic", "   "),
        ("page_number", "1"),
        ("page_number", 0),
        ("document_type", ".docx"),
        ("section", ""),
    ],
)
def test_invalid_metadata_fields(document_and_node, field, value):
    document, node = document_and_node
    if field == "logical_doc_id":
        del node.metadata["logical_doc_id"]
    else:
        node.metadata[field] = value

    with pytest.raises(MetadataValidationError):
        MetadataValidator.validate_nodes([node], [document])


def test_reserved_metadata_field(document_and_node):
    document, node = document_and_node
    node.metadata["document_id"] = "employee.pdf"

    with pytest.raises(MetadataValidationError):
        MetadataValidator.validate_nodes([node], [document])


def test_missing_parent_relationship(document_and_node):
    document, node = document_and_node
    node.relationships.clear()

    with pytest.raises(MetadataValidationError):
        MetadataValidator.validate_nodes([node], [document])


def test_inconsistent_parent_metadata(document_and_node):
    document, node = document_and_node
    node.metadata["page_number"] = 2

    with pytest.raises(MetadataValidationError):
        MetadataValidator.validate_nodes([node], [document])
