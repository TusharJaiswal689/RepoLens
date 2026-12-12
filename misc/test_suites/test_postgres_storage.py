from uuid import uuid4

import pytest
from llama_index.core.schema import TextNode

from app.core.dependency import Dependencies
from app.core.config import EMBED_DIM


@pytest.mark.integration
def test_postgres_vector_and_document_storage():
    vector_store = Dependencies.get_vector_store()
    docstore = Dependencies.get_docstore()
    embed_model = Dependencies.get_embed_model()
    node_id = f"postgres_test_{uuid4().hex}"
    test_user_id = uuid4()

    node = TextNode(
        id_=node_id,
        text="PostgreSQL supports vector similarity search.",
        metadata={
            "source": "postgres_test.txt",
            "user_id": str(test_user_id),
        },
    )

    try:
        node.embedding = embed_model.get_text_embedding(node.text)
        assert len(node.embedding) == EMBED_DIM

        vector_store.add([node])
        docstore.add_documents([node])

        stored_node = docstore.get_node(node.node_id)
        assert stored_node.text == node.text
        assert stored_node.metadata == node.metadata

        index = Dependencies.get_index(vector_store, embed_model)
        results = index.as_retriever(
            similarity_top_k=1,
            filters=Dependencies.get_user_filters(test_user_id),
        ).retrieve(
            "What supports vector search?"
        )

        assert results
        assert results[0].node.node_id == node.node_id
    finally:
        vector_store.delete_nodes(node_ids=[node.node_id])
        docstore.delete_document(node.node_id, raise_error=False)