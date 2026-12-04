from app.dependency import Dependencies

collection, _ = Dependencies.get_storage()

result = collection.get(
    include=["metadatas", "documents"]
)

print(f"\nTotal stored nodes: {len(result['ids'])}")

records = sorted(
    zip(
        result["ids"],
        result["metadatas"],
        result["documents"]
    ),
    key=lambda record: (
        record[1].get("logical_doc_id", ""),
        record[1].get("page_number", 0)
    )
)

for node_id, metadata, content in records:

    print("\n------------------------------")
    print(f"Node ID: {node_id}")
    print(f"Logical ID: {metadata.get('logical_doc_id')}")
    print(f"Parent ID: {metadata.get('ref_doc_id')}")
    print(f"Page: {metadata.get('page_number')}")
    print(f"Content: {content}")