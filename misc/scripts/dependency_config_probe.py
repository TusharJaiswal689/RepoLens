from app.core import config
from app.core.dependency import Dependencies


print("Database:", config.DB_NAME)
print("Schema:", config.DB_SCHEMA)
print("Vector table:", config.VECTOR_TABLE)
print("Document store table:", config.DOCSTORE_TABLE)
print("Embedding dimension:", config.EMBED_DIM)
print("Source file:", config.FILE_PATH)

print("Vector store:", type(Dependencies.get_vector_store()).__name__)
print("Document store:", type(Dependencies.get_docstore()).__name__)
print("Embed model:", type(Dependencies.get_embed_model()).__name__)
