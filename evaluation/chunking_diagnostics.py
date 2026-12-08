from llama_index.core.schema import BaseNode, MetadataMode
from llama_index.core.utils import get_tokenizer
from statistics import mean


def chunking_diagnostics(
    nodes: list[BaseNode],
    strategy: str,
    chunk_size: int = 250,
    sample_size: int = 2,
) -> None:

    tokenizer = get_tokenizer()

    print("\n--- CHUNKING DIAGNOSTICS ---")
    print(f"Strategy: {strategy}")
    print(f"Total Nodes: {len(nodes)}")

    if not nodes:
        print("No nodes generated.")
        return

    content_lengths = [
        len(tokenizer(node.get_content(
            metadata_mode=MetadataMode.NONE
        )))
        for node in nodes
    ]

    embedding_lengths = [
        len(tokenizer(node.get_content(
            metadata_mode=MetadataMode.EMBED
        )))
        for node in nodes
    ]

    print("\n--- CONTENT TOKEN STATISTICS ---")
    print(f"Minimum: {min(content_lengths)}")
    print(f"Average: {mean(content_lengths):.2f}")
    print(f"Maximum: {max(content_lengths)}")
    print(f"Total: {sum(content_lengths)}")

    print("\n--- EMBEDDING TOKEN STATISTICS ---")
    print(f"Minimum: {min(embedding_lengths)}")
    print(f"Average: {mean(embedding_lengths):.2f}")
    print(f"Maximum: {max(embedding_lengths)}")
    print(f"Total: {sum(embedding_lengths)}")

    print("\n--- NODE HEALTH ---")

    print(
        "Oversized Nodes:",
        sum(length > chunk_size
            for length in embedding_lengths)
    )

    print(
        "Empty Nodes:",
        sum(not node.get_content(
            metadata_mode=MetadataMode.NONE
        ).strip() for node in nodes)
    )

    print("\n--- SAMPLE NODES ---")

    for i, node in enumerate(
        nodes[:sample_size], start=1
    ):
        print(f"\nNode: {i}")
        print(f"Reference: {node.ref_doc_id}")
        print(f"Content Tokens: {content_lengths[i - 1]}")
        print(f"Embedding Tokens: {embedding_lengths[i - 1]}")
        print(f"Metadata: {node.metadata}")
        print(f"Content:\n{node.get_content()}")