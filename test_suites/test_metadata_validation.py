from llama_index.core import Document
from llama_index.core.schema import TextNode

from app.ingestion.metadata import (
    MetadataValidator,
    MetadataValidationError
)

document = Document(
    id_="employee.pdf:1",
    text="Employees receive annual salary revisions.",
    metadata={
        "logical_doc_id": "employee.pdf",
        "source": "employee.pdf",
        "document_type": ".pdf",
        "topic": "HR",
        "page_number": 1
    }
)


def create_node():
    return TextNode(
        text=document.text,
        metadata=document.metadata.copy(),
        relationships={
            # Inherit a reference to the original document
            NodeRelationship.SOURCE:
                document.as_related_node_info()
        }
    )


from llama_index.core.schema import NodeRelationship


def test(name, node, expected_valid):

    try:
        MetadataValidator.validate_nodes(
            nodes=[node],
            documents=[document]
        )

        print(f"{name}: {'PASS' if expected_valid else 'FAIL'}")

    except MetadataValidationError as e:

        print(f"{name}: {'FAIL' if expected_valid else 'PASS'}")
        print(f"  Reason: {e}")


# Valid metadata
test("Valid node", create_node(), True)

# Missing required field
node = create_node()
del node.metadata["logical_doc_id"]
test("Missing logical ID", node, False)

# Empty topic
node = create_node()
node.metadata["topic"] = "   "
test("Empty topic", node, False)

# Incorrect page number type
node = create_node()
node.metadata["page_number"] = "1"
test("String page number", node, False)

# Invalid page number
node = create_node()
node.metadata["page_number"] = 0
test("Zero page number", node, False)

# Unsupported document type
node = create_node()
node.metadata["document_type"] = ".docx"
test("Unsupported document type", node, False)

# Reserved metadata field
node = create_node()
node.metadata["document_id"] = "employee.pdf"
test("Reserved field", node, False)

# Invalid optional metadata
node = create_node()
node.metadata["section"] = ""
test("Empty section", node, False)

# Missing parent relationship
node = create_node()
node.relationships.clear()
test("Missing parent", node, False)

# Inconsistent parent metadata
node = create_node()
node.metadata["page_number"] = 2
test("Parent page mismatch", node, False)