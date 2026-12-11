from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

from app.services.ingestion.chunking import DocumentChunker


document = Document(
    id_="sample.md:1",
    text="# Training\nComplete three sessions each week.",
    metadata={
        "logical_doc_id": "sample.md",
        "source": "sample.md",
        "document_type": ".md",
        "topic": "Fitness",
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
print(f"Generated chunks: {len(nodes)}")
for node in nodes:
    print(node.metadata)
    print(node.text)
