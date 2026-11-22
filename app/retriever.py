import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core.postprocessor import SimilarityPostprocessor, SentenceTransformerRerank
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.schema import TextNode, QueryBundle
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.llms import MockLLM
from time import perf_counter

EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "qwen3:4b"
CHROMA_PATH = "app/chromadb"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection("90DayGym")

vector_store = ChromaVectorStore(chroma_collection=collection)

embed_model = OllamaEmbedding(model_name=EMBED_MODEL)

gen_model = Ollama(
    model=GEN_MODEL,
    request_timeout=120.0,
    thinking=False
)

def show_results(name, retriever, query):
    print(f"\n===== {name} =====")

    results = retriever.retrieve(query)

    for rank, result in enumerate(results, start=1):
        print(f"Rank: {rank}")
        print(f"Score: {result.score}")
        print(f"Text: {result.node.text[:200]}")
        # print(f"Metadata: {result.node.metadata["document_id"]}")
        print()

chroma_data = collection.get(include=["documents", "metadatas"])

nodes = [
    TextNode(text=doc, id_=doc_id, metadata=meta or {})
    for doc_id, doc, meta in zip(
        chroma_data["ids"], chroma_data["documents"], chroma_data["metadatas"]
    )
    if doc
]

index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    embed_model=embed_model
)

filters = MetadataFilters(
    filters=[
        ExactMatchFilter(
            key="source",
            value="90DayGym.pdf"
        )
    ]
)

# similarity_filter = SimilarityPostprocessor(similarity_cutoff=0.5)

# filtered_results = similarity_filter.postprocess_nodes(results)

semantic_retriever = index.as_retriever(similarity_top_k=3, filters=filters)

keyword_retriever = BM25Retriever.from_defaults(
    nodes=nodes,
    similarity_top_k=3,
    # stemmer=custom_stemmer,
    language="english"
)

hybrid_retriever = QueryFusionRetriever(
    retrievers=[
        semantic_retriever,
        keyword_retriever
    ],
    llm= MockLLM(),
    similarity_top_k=10,
    num_queries=1,
    mode="reciprocal_rerank",
    use_async=False
)

reranker = SentenceTransformerRerank(
    model=RERANKER_MODEL,
    top_n = 3,
    device="cpu",
    keep_retrieval_score=True
)

query = "What exercises should I perform on Day 1?"



# show_results("Dense", semantic_retriever, query)
# show_results("BM25", keyword_retriever, query)
# show_results("Hybrid", hybrid_retriever, query)

start = perf_counter()
candidates = hybrid_retriever.retrieve(query)
retrieval_time = perf_counter() - start

print("===== BEFORE RERANKING =====")
for rank, result in enumerate(candidates, 1):
    if rank == 4:
        break
    print(f"Rank: {rank}")
    print(f"Rerank score: {result.score}")
    print(f"Source: {result.node.metadata["source"]}")
    print(f"Text: {result.node.text[:200]}")
    print()


start = perf_counter()
reranked_results = reranker.postprocess_nodes(
    candidates,
    query_bundle=QueryBundle(query_str=query)
)
reranking_time = perf_counter() - start

print("===== AFTER RERANKING=====")
for rank, result in enumerate(reranked_results, 1):
    print(f"Rank: {rank}")
    print(f"Rerank score: {result.score}")
    print(f"Source: {result.node.metadata["source"]}")
    print(f"Text: {result.node.text[:200]}")
    print()

print(f"\nRetrieval Time: {retrieval_time:3f}s")
print(f"\nReranking Time: {reranking_time:3f}s")