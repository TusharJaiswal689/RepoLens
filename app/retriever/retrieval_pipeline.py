import logging
from pathlib import Path
from time import perf_counter

from llama_index.core import get_response_synthesizer
from llama_index.core.base.response.schema import Response
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import Memory
from llama_index.core.schema import QueryBundle

from app.core.dependency import Dependencies
from app.database.ops.conversation import ConversationStore
from evaluation.retrieval_diagnostics import (
    RetrievalDiagnostics,
    setup_retrieval_logger,
)
from app.retriever.context_selector import select_recent_messages
from app.retriever.prompt_templates import (
    QA_TEMPLATE,
    REFINE_TEMPLATE,
    REWRITE_TEMPLATE,
)

logger = logging.getLogger("app.retrieval")


class RetrievalPipeline:
    def __init__(self, diagnostics: RetrievalDiagnostics | None = None):
        self.diagnostics = diagnostics or RetrievalDiagnostics(logger=logger)
        self.diagnostics.stage("Initializing retrieval pipeline")

        # Storage and indexed nodes
        vector_store = Dependencies.get_vector_store()
        nodes = Dependencies.get_nodes(vector_store)

        # Models
        embed_model = Dependencies.get_embed_model()
        gen_model = Dependencies.get_gen_model()
        self.rewriter_model = Dependencies.get_rewriter_model()
        self.reranker = Dependencies.get_reranker()

        # Index and filters
        index = Dependencies.get_index(vector_store, embed_model)
        filters = Dependencies.get_filters()

        # Retrievers
        semantic_retriever = Dependencies.get_semantic_retriever(index, filters)
        keyword_retriever = Dependencies.get_keyword_retriever(nodes, filters)
        self.hybrid_retriever = Dependencies.get_hybrid_retriever(
            semantic_retriever,
            keyword_retriever,
        )

        # Conversation history and memory
        persisted_messages = ConversationStore.get_messages()
        role_map = {
            "user": MessageRole.USER,
            "assistant": MessageRole.ASSISTANT,
        }

        chat_history = [
            ChatMessage(
                role=role_map[message["role"]],
                content=message["content"],
            )
            for message in persisted_messages
        ]
        chat_history = select_recent_messages(chat_history, 1000)

        self.memory = Memory.from_defaults(
            chat_history=chat_history,
            token_limit=1000,
        )
        self.diagnostics.report_memory_loaded(len(chat_history))

        # Response synthesizer
        self.synthesizer = get_response_synthesizer(
            llm=gen_model,
            response_mode="compact",
            text_qa_template=QA_TEMPLATE,
            refine_template=REFINE_TEMPLATE,
        )

        self.diagnostics.stage("Retrieval pipeline initialized")

    # ====== HELPER FUNCTIONS ======

    @staticmethod
    def format_history(history: list[ChatMessage]) -> str:
        return "\n\n".join(
            f"{msg.role.value}: {msg.content}"
            for msg in history
        )

    # ====== RETRIEVAL PIPELINE ======

    def query(self, query: str) -> dict:
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty.")

        start = perf_counter()

        rewritten_query = self.rewrite_query(query)
        retrieved_chunks = self.retrieve_chunks(rewritten_query)
        reranked_chunks = self.rerank_chunks(rewritten_query, retrieved_chunks)
        response = self.generate_response(query, reranked_chunks)

        total_time = perf_counter() - start
        self.diagnostics.report_query_summary(total_time)

        return {
            "query": query,
            "rewritten_query": rewritten_query,
            "contexts": [node.node.text for node in response.source_nodes],
            "answer": response.response,
            "latency": round(total_time, 2),
        }

    def rewrite_query(self, query: str) -> str:
        recent_history = self.memory.get()
        conversation = self.format_history(recent_history)

        prompt = REWRITE_TEMPLATE.format_messages(
            query=query,
            history=conversation,
        )

        start = perf_counter()
        response = self.rewriter_model.chat(prompt)
        rewriting_time = perf_counter() - start

        rewritten_query = (response.message.content or "").strip()
        fell_back = not bool(rewritten_query)

        if fell_back:
            rewritten_query = query

        self.diagnostics.report_rewrite(
            original_query=query,
            rewritten_query=rewritten_query,
            duration=rewriting_time,
            fell_back=fell_back,
        )
        return rewritten_query

    def retrieve_chunks(self, rewritten_query: str):
        logger.debug("Retrieving chunks for query: %s", rewritten_query)
        start = perf_counter()
        retrieved_chunks = self.hybrid_retriever.retrieve(rewritten_query)
        retrieval_time = perf_counter() - start

        self.diagnostics.report_retrieval(
            nodes=retrieved_chunks,
            duration=retrieval_time,
        )
        return retrieved_chunks

    def rerank_chunks(self, rewritten_query: str, retrieved_chunks):
        if not retrieved_chunks:
            return []

        logger.debug("Reranking %d chunks...", len(retrieved_chunks))
        start = perf_counter()
        reranked_chunks = self.reranker.postprocess_nodes(
            retrieved_chunks,
            query_bundle=QueryBundle(query_str=rewritten_query),
        )
        reranking_time = perf_counter() - start

        self.diagnostics.report_rerank(
            nodes=reranked_chunks,
            duration=reranking_time,
        )
        return reranked_chunks

    def generate_response(self, og_query: str, reranked_chunks) -> Response:
        conversation = self.format_history(self.memory.get())

        start = perf_counter()
        if not reranked_chunks:
            response = Response(
                response="I cannot determine the answer from the document.",
                source_nodes=[],
            )
        else:
            response = self.synthesizer.synthesize(
                query=og_query,
                nodes=reranked_chunks,
                history=conversation,
            )
        response_time = perf_counter() - start
        answer = response.response

        self.diagnostics.report_synthesis(response_time)

        ConversationStore.save_turn(
            user_message=og_query,
            assistant_message=answer,
        )

        self.memory.put(
            ChatMessage(role=MessageRole.USER, content=og_query)
        )
        self.memory.put(
            ChatMessage(role=MessageRole.ASSISTANT, content=answer)
        )

        return response


if __name__ == "__main__":
    # Keep terminal clean (INFO) while saving full chunk rankings & scores to logs/retrieval.log (DEBUG)
    retrieval_logger = setup_retrieval_logger(
        level=logging.DEBUG,
        console_level=logging.INFO,
        file_level=logging.DEBUG,
        log_file=Path("logs/retrieval.log"),
    )

    try:
        diagnostics = RetrievalDiagnostics(logger=retrieval_logger)
        pipeline = RetrievalPipeline(diagnostics=diagnostics)
    except Exception as e:
        retrieval_logger.exception(
            "Initialization failed [%s]: %s", type(e).__name__, e
        )
        raise SystemExit(1)

    while True:
        query = input("You: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        try:
            result = pipeline.query(query)
            print(f"\nAssistant: {result['answer']}\n")
        except Exception as e:
            retrieval_logger.exception(
                "Query failed [%s]: %s", type(e).__name__, e
            )