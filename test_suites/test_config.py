
from llama_index.core import VectorStoreIndex
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core.postprocessor import SimilarityPostprocessor, SentenceTransformerRerank
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.schema import TextNode
import chromadb
from pathlib import Path

EMBED_MODEL = "nomic-embed-text"
FILE_PATH = Path("app/test_docs/OOPs_revision.pdf")
HASH_FILE = Path("app/document_hashes.json")
CHROMA_PATH = Path("app/chromadb")

GEN_MODEL = "qwen2.5:3b"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REWRITER_MODEL = "qwen2.5:3b"

# ====== SETUP ======
client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection("90DayGym")

vector_store = ChromaVectorStore(chroma_collection=collection)

# ====== MODELS ======
embed_model = OllamaEmbedding(
    model_name=EMBED_MODEL
    )

gen_model = Ollama(
    model=GEN_MODEL,
    request_timeout=120.0,
    thinking=False,
    context_window=4096,
    system_prompt="You are a helpful assistant. /no_think"
)

rewriter_model = Ollama(
    model=REWRITER_MODEL,
    request_timeout=120.0,
    temperature=0,
    context_window=4096
)

reranker = SentenceTransformerRerank(
    model=RERANKER_MODEL,
    top_n = 2,
    device="cpu",
    keep_retrieval_score=True
)

index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    embed_model=embed_model
)

# ====== FILTERS ======
filters = MetadataFilters(
    filters=[
        ExactMatchFilter(
            key="source",
            value="90DayGym.pdf"
        )
        # SimilarityPostprocessor(
        #     similarity_cutoff=0.4
        # )
    ]
)

# filtered_results = similarity_filter.postprocess_nodes(results)

# ====== RETRIEVERS ======

semantic_retriever = index.as_retriever(similarity_top_k=5, filters=filters)

chroma_data = collection.get(include=["documents", "metadatas"])
nodes = [
    TextNode(text=doc, id_=doc_id, metadata=meta or {})
    for doc_id, doc, meta in zip(
        chroma_data["ids"], chroma_data["documents"], chroma_data["metadatas"]
    )
    if doc
]

keyword_retriever = BM25Retriever.from_defaults(
    nodes=nodes,
    similarity_top_k=5,
    # stemmer=custom_stemmer,
    language="english"
)

hybrid_retriever = QueryFusionRetriever(
    retrievers=[
        semantic_retriever,
        keyword_retriever
    ],
    llm= MockLLM(),
    similarity_top_k=5,
    num_queries=1,
    mode="reciprocal_rerank",
    use_async=False
)