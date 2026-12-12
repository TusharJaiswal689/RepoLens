from uuid import UUID
from typing import Annotated

from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Depends, Request, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select

from llama_index.core import VectorStoreIndex
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core.postprocessor import SentenceTransformerRerank
# from llama_index.retrievers.bm25 import BM25Retriever
# from llama_index.core.retrievers import QueryFusionRetriever
# from llama_index.core.llms import MockLLM
# from llama_index.core.vector_stores.utils import metadata_dict_to_node
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.storage.docstore.postgres import PostgresDocumentStore
from llama_index.core.vector_stores.types import VectorStoreQueryMode



from app.database.models.models import User
from app.services.auth.user import Authentication, InvalidCredentialsError
from app.core.db_config import get_db
from app.core.config import (
    DB_URL,
    DB_SCHEMA,
    DOCSTORE_TABLE,
    EMBED_DIM,
    EMBED_MODEL,
    GEN_MODEL,
    RERANKER_MODEL,
    REWRITER_MODEL,
    VECTOR_TABLE,
)

class Dependencies:
    # ====== LIFESPAN SINGLETON BUILDERS (Called ONCE in main.py) ======
    @staticmethod
    def get_vector_store() -> PGVectorStore:
        base_uri, async_uri = _get_db_uri_strings()
        return PGVectorStore.from_params(
            connection_string=base_uri,
            async_connection_string=async_uri,
            schema_name=DB_SCHEMA,
            table_name=VECTOR_TABLE,
            embed_dim=EMBED_DIM,
            hybrid_search=True,
            text_search_config="english"
        )

    @staticmethod
    def get_docstore() -> PostgresDocumentStore:
        base_uri, _ = _get_db_uri_strings()
        return PostgresDocumentStore.from_uri(
            uri=base_uri,
            schema_name=DB_SCHEMA,
            table_name=DOCSTORE_TABLE,
        )

    @staticmethod
    def get_embed_model() -> OllamaEmbedding:
        return OllamaEmbedding(
            model_name=EMBED_MODEL,
            ollama_additional_kwargs={"options": {"num_gpu": 0}},
        )

    @staticmethod
    def get_gen_model() -> Ollama:
        return Ollama(
            model=GEN_MODEL,
            request_timeout=120.0,
            thinking=False,
            context_window=4096,
        )

    @staticmethod
    def get_rewriter_model() -> Ollama:
        return Ollama(
            model=REWRITER_MODEL,
            request_timeout=120.0,
            temperature=0,
            context_window=4096,
        )

    @staticmethod
    def get_reranker() -> SentenceTransformerRerank:
        return SentenceTransformerRerank(
            model=RERANKER_MODEL,
            top_n=2,
            device="cpu",
            keep_retrieval_score=True,
        )

    # ====== LIGHTWEIGHT PER-REQUEST HELPERS ======
    @staticmethod
    def get_user_filters(user_id: UUID) -> MetadataFilters:
        return MetadataFilters(
            filters=[ExactMatchFilter(key="user_id", value=str(user_id))]
        )

    @staticmethod
    def get_index(vector_store: PGVectorStore, embed_model: OllamaEmbedding) -> VectorStoreIndex:
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model,
        )

    # @staticmethod
    # def get_semantic_retriever(index: VectorStoreIndex, filters: MetadataFilters):
    #     return index.as_retriever(similarity_top_k=5, filters=filters)
    
    @staticmethod
    def get_hybrid_retriever(index: VectorStoreIndex, filters: MetadataFilters):
        return index.as_retriever(
            vector_store_query_mode=VectorStoreQueryMode.HYBRID,
            similarity_top_k=5,
            sparse_top_k=5,
            filters=filters,
        )


# ====== FASTAPI FACTORY DEPENDENCIES ======
def get_retrieval_pipeline(
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    from app.services.retriever.retrieval_pipeline import RetrievalPipeline

    return RetrievalPipeline(
        db=db,
        embed_model=request.app.state.embed_model,
        gen_model=request.app.state.llm_client,
        rewriter_model=request.app.state.rewriter_model,
        reranker=request.app.state.reranker,
        vector_store=request.app.state.vector_store,
    )

def get_ingestion_pipeline(
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    from app.services.ingestion.ingestion_pipeline import IngestionPipeline

    return IngestionPipeline(
        db=db,
        embed_model=request.app.state.embed_model,
        vector_store=request.app.state.vector_store,
        docstore=request.app.state.docstore,
    )

def get_document_lifecycle(request: Request):
    from app.services.file_handling.document_lifecycle import DocumentLifecycle

    return DocumentLifecycle(
        vector_store=request.app.state.vector_store,
        docstore=request.app.state.docstore,
    )

def _get_db_uri_strings() -> tuple[str, str]:
    """Returns (sync_or_base_uri, async_uri) as plain strings."""
    if isinstance(DB_URL, URL):
        raw_uri = DB_URL.render_as_string(hide_password=False)
    else:
        raw_uri = str(DB_URL)

    # Normalize to standard postgresql:// for LlamaIndex's urlparse
    base_uri = raw_uri.replace("postgresql+asyncpg://", "postgresql://").replace(
        "postgresql+psycopg2://", "postgresql://"
    )
    async_uri = base_uri.replace("postgresql://", "postgresql+asyncpg://", 1)
    return base_uri, async_uri

bearer_scheme = HTTPBearer(auto_error=False)

async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
    auth: Authentication = Depends(Authentication),
) -> User:
    auth_header = {"WWW-Authenticate": "Bearer"}

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated.",
            headers=auth_header,
        )

    try:
        user_id = auth.decode_jwt(credentials.credentials)
    except InvalidCredentialsError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers=auth_header,
        )

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalars().first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists.",
            headers=auth_header,
        )

    return user

CurrentUser = Annotated[User, Depends(get_current_user)]






    # ====== STORAGE ======

    # @staticmethod
    # def get_storage():
    #     client = chromadb.PersistentClient(path=CHROMA_PATH)

    #     collection = client.get_or_create_collection(
    #         COLLECTION_NAME
    #     )

    #     vector_store = ChromaVectorStore(
    #         chroma_collection=collection
    #     )

    #     return collection, vector_store
    
# ====== FILTERS ======

    # @staticmethod
    # def get_filters():
    #     return MetadataFilters(
    #         filters=[
    #             ExactMatchFilter(
    #                 key="source",
    #                 value=FILE_PATH.name
    #             )
    #         ]
    #     )

    # ====== NODE RECONSTRUCTION ======

    # @staticmethod
    # def get_nodes(collection):
    #     chroma_data = collection.get(
    #         where={"source": FILE_PATH.name},
    #         include=["documents", "metadatas"]
    #     )

    #     nodes = []

    #     for doc, metadata in zip(
    #         chroma_data["documents"],
    #         chroma_data["metadatas"]
    #     ):
    #         if not doc:
    #             continue

    #         node = metadata_dict_to_node(metadata)
    #         node.set_content(doc)
    #         nodes.append(node)

    #     if not nodes:
    #         raise RuntimeError(
    #             f"No indexed documents found for {FILE_PATH.name}. "
    #             "Run ingestion_pipeline.py first."
    #         )

    #     return nodes
    # @staticmethod
    # def get_nodes(vector_store):
    #     nodes = vector_store.get_nodes(
    #         filters=Dependencies.get_filters()
    #     )

    #     if not nodes:
    #         raise RuntimeError(
    #             f"No indexed documents found. "
    #             "Run ingestion_pipeline.py first."
    #         )

    #     return nodes

    # ====== RETRIEVERS ======
    # @staticmethod
    # def get_keyword_retriever(nodes, filters):
    #     return BM25Retriever.from_defaults(
    #         nodes=nodes,
    #         similarity_top_k=5,
    #         language="english",
    #         filters=filters
    #     )

    # @staticmethod
    # def get_hybrid_retriever(
    #     semantic_retriever,
    #     keyword_retriever
    # ):
    #     return QueryFusionRetriever(
    #         retrievers=[
    #             semantic_retriever,
    #             keyword_retriever
    #         ],
    #         llm=MockLLM(),
    #         similarity_top_k=5,
    #         num_queries=1,
    #         mode="reciprocal_rerank",
    #         use_async=False
    #     )