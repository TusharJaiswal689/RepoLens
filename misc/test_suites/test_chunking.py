from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

from app.services.ingestion.chunking import DocumentChunker


def test_document_chunker_produces_valid_metadata_nodes():
    document = Document(
        id_= "employee.md:1",
        text="# Salary Policy\nEmployees receive annual revisions.",
        metadata={
            "logical_doc_id": "employee.md",
            "source": "employee.md",
            "document_type": ".md",
            "topic": "HR",
        },
    )

    chunker = DocumentChunker(
        sentence_splitter=SentenceSplitter(
            chunk_size=250,
            chunk_overlap=50,
            include_metadata=True,
        ),
        markdown_parser=MarkdownNodeParser(include_metadata=True),
        structure_aware=True,
    )

    nodes = chunker([document])

    assert nodes
    assert all(node.text.strip() for node in nodes)
    assert all(node.metadata["logical_doc_id"] == "employee.md" for node in nodes)
