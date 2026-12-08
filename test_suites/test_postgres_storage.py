from llama_index.core.schema import TextNode
from app.core.dependency import Dependencies
from app.core.config import EMBED_DIM

vector_store = Dependencies.get_vector_store()
docstore = Dependencies.get_docstore()
embed_model = Dependencies.get_embed_model()

node = TextNode(
    id_="postgres_test_node",
    text="PostgreSQL supports vector similarity search.",
    metadata={"source": "postgres_test.txt"}
)

node.embedding = embed_model.get_text_embedding(node.text)

assert len(node.embedding) == EMBED_DIM
print("Embedding dimension:", len(node.embedding))

# Vector storage
vector_store.add([node])
print("Vector insertion: PASS")

# Document storage
docstore.add_documents([node])
print("Document insertion: PASS")

# Document retrieval
stored_node = docstore.get_node(node.node_id)

assert stored_node.text == node.text
assert stored_node.metadata == node.metadata

print("Document retrieval: PASS")

# Semantic retrieval
index = Dependencies.get_index(vector_store, embed_model)

retriever = index.as_retriever(similarity_top_k=1)
results = retriever.retrieve("What supports vector search?")

assert results
assert results[0].node.node_id == node.node_id

print("Vector retrieval: PASS")
print("Retrieved:", results[0].node.text)
print("Score:", results[0].score)

# Cleanup
vector_store.delete_nodes(node_ids=[node.node_id])
docstore.delete_document(node.node_id)

print("Test records removed")