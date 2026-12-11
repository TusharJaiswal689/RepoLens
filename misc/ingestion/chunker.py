
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter, MarkdownNodeParser

import re

from misc.evaluation.chunking_diagnostics import chunking_diagnostics

long_text = """
# Employee Handbook

## Leave Policy

Employees receive 20 paid leaves annually.

## Salary Policy

"""

long_text += "\n\n".join(
    f"Salary provision {i}: Employees receive compensation "
    "based on their department, experience, performance "
    "rating and applicable organizational policies."
    for i in range(1, 31)
)

long_text += """

## Performance Review

Performance reviews are conducted every 90 days.
"""

long_document = Document(
    text=long_text,
    id_="employee_handbook.pdf:3",
    metadata={
        "source": "employee_handbook.pdf",
        "document_type": ".pdf",
        "topic": "HR",
        "page_number": 3,
    },
)

sentence_splitter = SentenceSplitter(
    chunk_size=250,
    chunk_overlap=50,
    include_metadata=True,
)

markdown_parser = MarkdownNodeParser(
    include_metadata=True,
)

def inspect_nodes(strategy, nodes):
    print(f"\n{'=' * 60}")
    print(f"STRATEGY: {strategy}")
    print(f"TOTAL NODES: {len(nodes)}")
    print(f"{'=' * 60}")

    for i, node in enumerate(nodes, start=1):
        print(f"\n--- NODE {i} ---")
        print(f"Node ID: {node.node_id}")
        print(f"Reference Document ID: {node.ref_doc_id}")
        print(f"Metadata: {node.metadata}")
        print(f"Content:\n{node.text}")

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

sentence_nodes = sentence_splitter.get_nodes_from_documents(
    [long_document]
)

markdown_nodes = markdown_parser.get_nodes_from_documents(
    [long_document]
)

markdown_nodes = enrich_section_metadata(markdown_nodes)

combined_nodes = sentence_splitter(markdown_nodes)

chunking_diagnostics(
    sentence_nodes,
    "SentenceSplitter",
    sample_size=0,
)

chunking_diagnostics(
    markdown_nodes,
    "MarkdownNodeParser",
    sample_size=0,
)

chunking_diagnostics(
    combined_nodes,
    "Combined Strategy",
    sample_size=0,
)