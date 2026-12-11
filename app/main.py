from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from app.core.db_config import Base, engine
from app.core.dependency import Dependencies
from app.routers import chats
from app.routers import users
from app.routers import documents
from misc.evaluation.ingestion_diagnostics import setup_ingestion_logger
from misc.evaluation.retrieval_diagnostics import setup_retrieval_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    setup_ingestion_logger(level=logging.INFO)
    setup_retrieval_logger(level=logging.INFO, file_level=logging.DEBUG)

    app.state.llm_client = Dependencies.get_gen_model()
    app.state.embed_model = Dependencies.get_embed_model()
    app.state.reranker = Dependencies.get_reranker()
    app.state.rewriter_model = Dependencies.get_rewriter_model()
    app.state.vector_store = Dependencies.get_vector_store()
    app.state.docstore = Dependencies.get_docstore()

    yield

    await engine.dispose()


app = FastAPI(title="RAG API", lifespan=lifespan)

app.include_router(users.router)
app.include_router(documents.router)
app.include_router(chats.router)
