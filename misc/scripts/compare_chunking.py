import re
from pathlib import Path

from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

from misc.evaluation.chunking_diagnostics import chunking_diagnostics
from app.services.ingestion.doc_loader import DocumentLoader


FILE_PATH = Path("app/data/90DayGym.pdf")

loader = DocumentLoader()
documents = loader.load_documents(FILE_PATH, topic="Fitness")

for index, document in enumerate(documents, start=1):
    unit_number = document.metadata.get("page_number", index)
    document.id_ = f"{FILE_PATH.name}:{unit_number}"
    document.set_content(document.text.strip())

documents = [document for document in documents if document.text.strip()]

sentence_splitter = SentenceSplitter(
    chunk_size=250,
    chunk_overlap=50,
    include_metadata=True,
)
markdown_parser = MarkdownNodeParser(include_metadata=True)

sentence_nodes = sentence_splitter.get_nodes_from_documents(documents)
markdown_nodes = markdown_parser.get_nodes_from_documents(documents)

for node in markdown_nodes:
    match = re.match(
        r"^#{1,6}[ \t]+(.+)$",
        node.text.lstrip(),
        re.MULTILINE,
    )
    if match:
        node.metadata["section"] = match.group(1).strip()

combined_nodes = sentence_splitter(markdown_nodes)

chunking_diagnostics(sentence_nodes, "SentenceSplitter", sample_size=2)
chunking_diagnostics(combined_nodes, "MarkdownNodeParser + SentenceSplitter", sample_size=2)
