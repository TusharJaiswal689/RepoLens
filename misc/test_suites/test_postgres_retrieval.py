import pytest

from app.core.dependency import Dependencies
from app.core.config import FILE_PATH


@pytest.mark.integration
def test_dense_and_sparse_retrieval_return_source_nodes():
    vector_store = Dependencies.get_vector_store()
    embed_model = Dependencies.get_embed_model()
    nodes = Dependencies.get_nodes(vector_store)
    filters = Dependencies.get_filters()
    index = Dependencies.get_index(vector_store, embed_model)

    dense = Dependencies.get_semantic_retriever(index, filters)
    sparse = Dependencies.get_keyword_retriever(nodes, filters)
    query = "What are the exercises for Day 1?"

    for retriever in (dense, sparse):
        results = retriever.retrieve(query)
        assert results
        assert all(
            result.node.metadata["source"] == FILE_PATH.name
            for result in results
        )
