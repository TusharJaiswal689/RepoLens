
import chromadb

from llama_index.core import VectorStoreIndex
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.vector_stores.utils import metadata_dict_to_node

from app.config import (
    CHROMA_PATH,
    EMBED_MODEL,
    GEN_MODEL,
    RERANKER_MODEL,
    REWRITER_MODEL,
    COLLECTION_NAME,
    FILE_PATH
)


class Dependencies:

    # ====== STORAGE ======

    @staticmethod
    def get_storage():
        client = chromadb.PersistentClient(path=CHROMA_PATH)

        collection = client.get_or_create_collection(
            COLLECTION_NAME
        )

        vector_store = ChromaVectorStore(
            chroma_collection=collection
        )

        return collection, vector_store

    # ====== MODELS ======

    @staticmethod
    def get_embed_model():
        return OllamaEmbedding(
            model_name=EMBED_MODEL
        )

    @staticmethod
    def get_gen_model():
        return Ollama(
            model=GEN_MODEL,
            request_timeout=120.0,
            thinking=False,
            context_window=4096
        )

    @staticmethod
    def get_rewriter_model():
        return Ollama(
            model=REWRITER_MODEL,
            request_timeout=120.0,
            temperature=0,
            context_window=4096
        )

    @staticmethod
    def get_reranker():
        return SentenceTransformerRerank(
            model=RERANKER_MODEL,
            top_n=2,
            device="cpu",
            keep_retrieval_score=True
        )

    # ====== INDEX ======

    @staticmethod
    def get_index(vector_store, embed_model):
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model
        )

    # ====== FILTERS ======

    @staticmethod
    def get_filters():
        return MetadataFilters(
            filters=[
                ExactMatchFilter(
                    key="source",
                    value=FILE_PATH.name
                )
            ]
        )

    # ====== NODE RECONSTRUCTION ======

    @staticmethod
    def get_nodes(collection):
        chroma_data = collection.get(
            where={"source": FILE_PATH.name},
            include=["documents", "metadatas"]
        )

        nodes = []

        for doc, metadata in zip(
            chroma_data["documents"],
            chroma_data["metadatas"]
        ):
            if not doc:
                continue

            node = metadata_dict_to_node(metadata)
            node.set_content(doc)
            nodes.append(node)

        if not nodes:
            raise RuntimeError(
                f"No indexed documents found for {FILE_PATH.name}. "
                "Run ingestion_pipeline.py first."
            )

        return nodes

    # ====== RETRIEVERS ======

    @staticmethod
    def get_semantic_retriever(index, filters):
        return index.as_retriever(
            similarity_top_k=5,
            filters=filters
        )

    @staticmethod
    def get_keyword_retriever(nodes, filters):
        return BM25Retriever.from_defaults(
            nodes=nodes,
            similarity_top_k=5,
            language="english",
            filters=filters
        )

    @staticmethod
    def get_hybrid_retriever(
        semantic_retriever,
        keyword_retriever
    ):
        return QueryFusionRetriever(
            retrievers=[
                semantic_retriever,
                keyword_retriever
            ],
            llm=MockLLM(),
            similarity_top_k=5,
            num_queries=1,
            mode="reciprocal_rerank",
            use_async=False
        )
