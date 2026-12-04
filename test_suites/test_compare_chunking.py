from pathlib import Path
import re

from llama_index.core.node_parser import MarkdownNodeParser,SentenceSplitter

from app.ingestion.doc_loader import DocumentLoader
from app.evaluation.chunking_diagnostics import chunking_diagnostics

FILE_PATH = Path("app/data/90DayGym.pdf")

loader = DocumentLoader()

documents = loader.load_documents(
    FILE_PATH,
    topic="Fitness",
)

for i, doc in enumerate(documents, start=1):
    unit_number = doc.metadata.get("page_number", i)

    doc.id_ = f"{FILE_PATH.name}:{unit_number}"
    doc.set_content(doc.text.strip())

documents = [
    doc for doc in documents
    if doc.text.strip()
]

def enrich_section_metadata(nodes):
    for node in nodes:
        match = re.match(
            r"^#{1,6}\s+(.+)$",
            node.text.lstrip(),
            re.MULTILINE,
        )

        if match:
            node.metadata["section"] = match.group(1).strip()

    return nodes

sentence_splitter = SentenceSplitter(
    chunk_size=250,
    chunk_overlap=50,
    include_metadata=True,
)

markdown_parser = MarkdownNodeParser(
    include_metadata=True,
)

# Baseline
sentence_nodes = sentence_splitter.get_nodes_from_documents(
    documents
)

# Candidate
markdown_nodes = markdown_parser.get_nodes_from_documents(
    documents
)

markdown_nodes = enrich_section_metadata(markdown_nodes)

combined_nodes = sentence_splitter(markdown_nodes)

# Diagnostics
chunking_diagnostics(
    sentence_nodes,
    "SentenceSplitter",
    sample_size=2,
)