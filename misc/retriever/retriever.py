from llama_index.core.schema import QueryBundle
from time import perf_counter
from misc.test_config import gen_model, rewriter_model, hybrid_retriever

# ====== COMPARE SCORE ======
def show_results(name, retriever, query):
    print(f"\n===== {name} =====")

    results = retriever.retrieve(query)

    for rank, result in enumerate(results, start=1):
        print(f"Rank: {rank}")
        print(f"Score: {result.score}")
        print(f"Text: {result.node.text[:200]}")
        # print(f"Metadata: {result.node.metadata["document_id"]}")
        print()

# show_results("Dense", semantic_retriever, query)
# show_results("BM25", keyword_retriever, query)
# show_results("Hybrid", hybrid_retriever, query)

# ====== RERANKER ======
def reranking(query: str, reranker):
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

# ====== QUERY REWRITING ======
def rewrite_query(query: str) -> str:
    prompt = f"""
You rewrite search queries for gym training documents.

Rewrite the following query to improve document retrieval.
Preserve the original meaning.
Do not answer the question.
Return only one rewritten query.

Query: {query}
Rewritten query:
"""

    response = rewriter_model.complete(prompt)
    return response.text.strip()

# ====== COMPARE QUERY RESULTS ======
# queries = [
#     "How do I keep getting stronger?",
#     "What should I increase?",
#     "How much rest do I need between workouts?",
# ]

def compare_results(queries, rewritten, semantic_retriever):
    for query in queries:
        rewritten = rewrite_query(query)

        original_result = semantic_retriever.retrieve(query)
        rewritten_result = semantic_retriever.retrieve(rewritten)

        print(f"Original: {query}")
        print(f"Rewritten: {rewritten}")

        print("\nOriginal Result:")
        for rank, node in enumerate(original_result, 1):
            print(f"Chunk {rank}")
            print(f"Node_ID: {node.node.node_id}")
            print(f"Score: {round(node.score, 3) if node.score is not None else None}")
            print(f"Text: {node.text[:150]}\n")

        print("\nRewritten Result:")
        for rank, node in enumerate(rewritten_result, 1):
            print(f"Chunk {rank}")
            print(f"Node_ID: {node.node.node_id}")
            print(f"Score: {round(node.score, 3) if node.score is not None else None}")
            print(f"Text: {node.text[:300]}\n")

from llama_index.core.llms import ChatMessage, MessageRole

def history_test():
    history = [
        ChatMessage(
            role= MessageRole.SYSTEM,
            content= "You are a helpful fitness assistant"
        )
    ]

    while True:
        query = input("You: ").strip()

        if query.lower() == "exit":
            break

        history.append(
            ChatMessage(
                role= MessageRole.USER,
                content=query
            )
        )

        response = gen_model.chat(history)
        answer = response.message.content

        print("Assistant: ", answer)

        history.append(
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=answer
            )
        )

history_test()