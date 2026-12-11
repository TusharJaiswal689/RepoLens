from llama_index.core import Document
from llama_index.core.schema import TextNode, NodeRelationship

from app.services.file_handling.metadata import (
    MetadataValidator,
    MetadataValidationError,
)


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

cases = {
    "valid": node,
    "missing logical ID": TextNode(
        text=node.text,
        metadata={key: value for key, value in node.metadata.items() if key != "logical_doc_id"},
        relationships=node.relationships,
    ),
    "empty topic": TextNode(
        text=node.text,
        metadata={**node.metadata, "topic": "   "},
        relationships=node.relationships,
    ),
}

for name, candidate in cases.items():
    try:
        MetadataValidator.validate_nodes([candidate], [document])
        print(f"{name}: PASS")
    except MetadataValidationError as error:
        print(f"{name}: FAIL - {error}")
