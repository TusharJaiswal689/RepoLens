from llama_index.core.vector_stores import MetadataFilters

from app.dependency import Dependencies

vector_store = Dependencies.get_vector_store()

nodes = vector_store.get_nodes(filters=MetadataFilters(filters=[]))

print(f"\nTotal stored nodes: {len(nodes)}")

records = sorted(
    nodes,
    key=lambda node: (
        node.metadata.get("logical_doc_id", ""),
        node.metadata.get("page_number", 0)
    )
)

for node in records:

    print("\n------------------------------")
    print(f"Node ID: {node.node_id}")
    print(f"Logical ID: {node.metadata.get('logical_doc_id')}")
    print(f"Parent ID: {node.ref_doc_id}")
    print(f"Page: {node.metadata.get('page_number')}")
    print(f"Content: {node.text}")