from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage
#from llama_index.core import Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from ingestion.embedder import embed_model
from ingestion.chunker import nodes
import chromadb

# documents = [
#         Document(
#         text ="Employee receive 20 days of annual leave.",
#         metdata= {"source":"hr_policy"}
#     )
# ]

# index = VectorStoreIndex.from_documents(
#     documents,
#     embed_model=embed_model
# )

# print("index created")

# storage_context = StorageContext.from_defaults(persist_dir="test/vector_store/")
# print("Cached index loaded!")

# index = VectorStoreIndex(
#     nodes=nodes,
#     embed_model=embed_model,
#     show_progress=True
# )

#     index.storage_context.persist(persist_dir="test/vector_store/")

#     print(f"Indexed nodes: {len(nodes)}")

client = chromadb.PersistentClient(path="test/chroma_db")

collection = client.get_or_create_collection("rag_documents")

vector_store = ChromaVectorStore(chroma_collection=collection)

storage_context = StorageContext.from_defaults(vector_store=vector_store)

print("--- INDEXING ---")
index = VectorStoreIndex(
    nodes=nodes,
    storage_context=storage_context,
    embed_model=embed_model,
    show_progress=True
)


