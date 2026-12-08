from time import perf_counter

from llama_index.core.schema import QueryBundle
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core import get_response_synthesizer
from llama_index.core.memory import Memory
from llama_index.core.base.response.schema import Response

from app.core.dependency import Dependencies
from app.retriever.prompt_templates import QA_TEMPLATE, REWRITE_TEMPLATE, REFINE_TEMPLATE
from app.database.ops.conversation import ConversationStore
from app.retriever.context_selector import select_recent_messages

class RetrievalPipeline:
    def __init__(self):
        print("--- INITIALIZING RETRIEVAL PIPELINE ---")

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
        semantic_retriever = Dependencies.get_semantic_retriever(
            index, filters
        )

        keyword_retriever = Dependencies.get_keyword_retriever(
            nodes, filters
        )

        self.hybrid_retriever = Dependencies.get_hybrid_retriever(
            semantic_retriever,
            keyword_retriever
        )

        persisted_messages = ConversationStore.get_messages()
        role_map = {
            "user": MessageRole.USER,
            "assistant": MessageRole.ASSISTANT
        }

        chat_history= [
            ChatMessage(
                role=role_map[message["role"]],
                content=message["content"]
            )
            for message in persisted_messages
        ]

        chat_history = select_recent_messages(chat_history, 1000)

        self.memory = Memory.from_defaults(
            chat_history=chat_history,
            token_limit=1000
        )

        print(f"Loaded {len(chat_history)} messages into memory.\n")

        # Response synthesizer
        self.synthesizer = get_response_synthesizer(
            llm=gen_model,
            response_mode="compact",
            text_qa_template=QA_TEMPLATE,
            refine_template=REFINE_TEMPLATE
        )

        print("--- RETRIEVAL PIPELINE INITIALIZED ---")

    # ====== HELPER FUNCTIONS ======
    @staticmethod
    def show_results(name, nodes):
        print(f"\n===== {name} =====")

        for rank, node in enumerate(nodes, start=1):
            print(f"Rank: {rank}")
            print(f"Score: {node.score}")
            print(f"Text: {node.node.text[:200]}")
            # print(f"Metadata: {node.node.metadata["document_id"]}")
            print("\n\n")

    @staticmethod
    def format_history(history: list[ChatMessage]) -> str:
        return "\n\n".join(
            f"{msg.role.value}: {msg.content}"
            for msg in history
    )

    # ====== RETRIEVAL PIPELINE ======
    def query(self, query: str):
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty.")
        
        start = perf_counter()

        rewritten_query = self.rewrite_query(query)
        retrieved_chunks = self.retrieve_chunks(rewritten_query)
        reranked_chunks = self.rerank_chunks(rewritten_query, retrieved_chunks)
        response = self.generate_response(query, reranked_chunks)

        final = perf_counter() - start
        print(f"Total Time: {final:.2f}")

        return {
            "query":query,
            "rewritten_query":rewritten_query,
            "contexts":[node.node.text for node in response.source_nodes],
            "answer":response.response,
            "latency":round(final, 2)
        }

    def rewrite_query(self, query: str) -> str:
        recent_history = self.memory.get()
        conversation = self.format_history(recent_history)

        prompt = REWRITE_TEMPLATE.format_messages(
            query=query,
            history=conversation
        )

        start = perf_counter()
        response = self.rewriter_model.chat(prompt)
        rewriting_time = perf_counter()-start
        print(f"Rewriting Time: {rewriting_time:2f}\n")

        rewritten_query = (response.message.content or "").strip()

        if not rewritten_query:
            print("Query rewriting returned empty content. Using original query.")
            rewritten_query = query

        print(f"\nREWRITTEN QUERY: {rewritten_query}\n")
        return rewritten_query

    def retrieve_chunks(self, rewritten_query: str):
        print("Retrieving Chunks...")
        start = perf_counter()
        retrieved_chunks = self.hybrid_retriever.retrieve(rewritten_query)
        retrieval_time = perf_counter() - start
        print(f"Retrieval Time: {retrieval_time:2f}\n")
        self.show_results("NORERANK", retrieved_chunks)
        return retrieved_chunks

    def rerank_chunks(self, rewritten_query: str, retrieved_chunks):
        if not retrieved_chunks:
            return []

        print("Reranking Chunks...")
        start = perf_counter()
        reranked_chunks = self.reranker.postprocess_nodes(
            retrieved_chunks,
            query_bundle=QueryBundle(query_str=rewritten_query)
        )
        reranking_time = perf_counter() - start
        print(f"Reranking Time: {reranking_time:2f}\n")
        self.show_results("RERANK", reranked_chunks)
        return reranked_chunks

    def generate_response(self, og_query: str, reranked_chunks):
        conversation = self.format_history(self.memory.get())

        start = perf_counter()

        if not reranked_chunks:
            response = Response(
                response="I cannot determine the answer from the document.",
                source_nodes=[]
            )
        else:
            response = self.synthesizer.synthesize(
                query=og_query,
                nodes=reranked_chunks,
                history=conversation
            )

        response_time = perf_counter() - start
        answer = response.response

        print(f"Response Time: {response_time:.2f}")

        ConversationStore.save_turn(
            user_message=og_query,
            assistant_message=answer
        )

        self.memory.put(
            ChatMessage(role=MessageRole.USER, content=og_query)
        )

        self.memory.put(
            ChatMessage(role=MessageRole.ASSISTANT, content=answer)
        )

        return response
    

if __name__ == "__main__":
    try:
        pipeline = RetrievalPipeline()
    except Exception as e:
        print(f"Initialization failed [{type(e).__name__}]: {e}")
        raise SystemExit(1)

    while True:
        query = input("You: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        try:
            result = pipeline.query(query)
            print(result["answer"])

        except Exception as e:
            print(f"Query failed [{type(e).__name__}]: {e}")