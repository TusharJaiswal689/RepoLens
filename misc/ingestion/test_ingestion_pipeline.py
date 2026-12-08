from llama_index.core import Document
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.ingestion import IngestionPipeline, IngestionCache, DocstoreStrategy
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from time import perf_counter
from pathlib import Path
import chromadb

CHROMA_PATH = Path("test/chromadb")
EMBED_MODEL = "nomic-embed-text"
PIPELINE_CACHE = Path("test/ingestion_cache.json")
DOCSTORE_CACHE = Path("test/docstore.json")

client = chromadb.PersistentClient(path = CHROMA_PATH)
collection = client.get_or_create_collection(name="ingestion_experiment")
vector_store = ChromaVectorStore(chroma_collection=collection)
# documents = [Document(id_= "java_document", text="Java supports object-oriented programming.")]

docstore = (
    SimpleDocumentStore.from_persist_path(persist_path=str(DOCSTORE_CACHE))
    if DOCSTORE_CACHE.exists() and DOCSTORE_CACHE.stat().st_size > 0
    else SimpleDocumentStore()
)

splitter = SentenceSplitter(chunk_size=250,chunk_overlap=50)

embed_model = OllamaEmbedding(model_name=EMBED_MODEL)

cache = (
    IngestionCache.from_persist_path(persist_path=PIPELINE_CACHE)
    if PIPELINE_CACHE.exists() and PIPELINE_CACHE.stat().st_size > 0
    else IngestionCache()
    )


pipeline = IngestionPipeline(
    transformations=[splitter, embed_model],
    cache=cache,
    vector_store=vector_store,
    docstore=docstore,
    docstore_strategy=DocstoreStrategy.UPSERTS
)

texts = [
    "Java supports object-oriented programming.",
    "Java supports object-oriented programming.",
    "Java supports multithreading.",
    "Java supports object-oriented programming."
]

for i, text in enumerate(texts, start=1):

    documents=[
        Document(
            id_="java_documents",
            text=text
        )
    ]

    start = perf_counter()

    nodes = pipeline.run(documents=documents)

    print(f"{perf_counter()-start:.4f}s")

    print(f"\nRun {i}")
    print(f"Returned nodes: {len(nodes)}")
    print(f"Stored nodes: {collection.count()}")
    print(f"Stored IDs: {collection.get()["ids"]}")
    print(f"Stored texts: {collection.get()["documents"]}")

pipeline.cache.persist(persist_path=PIPELINE_CACHE)
docstore.persist(persist_path=str(DOCSTORE_CACHE))

print(docstore.get_all_document_hashes())
print(docstore.get_document_hash("java_documents"))
print(documents[0].hash)