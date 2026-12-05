from app.dependency import Dependencies
from app.config import FILE_PATH

vector_store = Dependencies.get_vector_store()
embed_model = Dependencies.get_embed_model()

nodes = Dependencies.get_nodes(vector_store)
filters = Dependencies.get_filters()

index = Dependencies.get_index(
    vector_store,
    embed_model
)

dense = Dependencies.get_semantic_retriever(
    index, filters
)

sparse = Dependencies.get_keyword_retriever(
    nodes, filters
)

query = "What are the exercises for Day 1?"

print(f"Loaded nodes: {len(nodes)}")

for name, retriever in [
    ("DENSE", dense),
    ("SPARSE", sparse)
]:
    results = retriever.retrieve(query)

    assert results, f"{name} returned no results"

    print(f"\n--- {name} ---")

    for rank, result in enumerate(results, start=1):
        assert result.node.metadata["source"] == FILE_PATH.name

        print(f"Rank: {rank}")
        print(f"Score: {result.score}")
        print(f"Text: {result.node.text[:150]}\n")

    print(f"{name}: PASS")