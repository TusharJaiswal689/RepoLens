from llama_index.embeddings.ollama import OllamaEmbedding
# from llama_index.core.base.embeddings.base import similarity
# from chunker import nodes

embed_model = OllamaEmbedding(
    model_name="nomic-embed-text"
)

# texts = [
#     "Employee receive 20 days of annual leave.",
#     "The company provides paid holidays.",
#     "PostgreSQL supports database indexing."
#     ]

# query = "How many vacations days do employees get."
# query_vector = embed_model.get_text_embedding(query)

# print(f"Dimensions: {len(query_vector)}")
# print(f"First 5 values: {query_vector[:5]}")

# for text in texts:
#     text_vector = embed_model.get_text_embedding(text)

#     score = similarity(query_vector, text_vector)
#     print(f"Score: {score:.3f} | {text}")


# for node in nodes:
#     vector = embed_model.get_text_embedding(node.get_content(metadata_mode="embed"))

#     node.embedding = vector

# print(f"Total embedded chunks: {len(nodes)}")
# print(f"Vector Dimensions: {len(nodes[0].embedding)}")