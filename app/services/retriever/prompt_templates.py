from llama_index.core.prompts import ChatPromptTemplate
from llama_index.core.llms import ChatMessage, MessageRole

QA_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(
            role=MessageRole.SYSTEM,
            content=(
                "You are a gym training assistant. Answer the user's question using ONLY "
                "the provided Context.\n"
                "Rules:\n"
                "1. If the question is about gym training, exercises, fitness, or workout routines, "
                "answer clearly and directly from the Context.\n"
                "2. If the Context does not contain the answer, say: "
                "'I cannot determine the answer from the document.'\n"
                "3. Only if the question is completely unrelated to fitness/gym (e.g., coding, politics, movies), "
                "respond exactly: 'I can only answer gym and fitness-related questions.'\n"
                "4. Never copy previous refusal messages from history if the current question is about workouts."
            ),
        ),
        ChatMessage(
            role=MessageRole.USER,
            content=(
                "Conversational History:\n{history}\n\n"
                "Context:\n{context_str}\n\n"
                "Question: {query_str}\n"
                "Answer:"
            ),
        ),
    ]
)

REWRITE_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(
            role=MessageRole.SYSTEM,
            content=(
                "You are a search query rewriter for a workout document database.\n"
                "Task: Rewrite the user's Query into a concise, standalone search query.\n"
                "Strict Rules:\n"
                "- NEVER answer the question.\n"
                "- NEVER list exercises or give explanations.\n"
                "- Resolve pronouns (like 'it', 'that day') using Conversational History only if relevant.\n"
                "- If the Query is already clear or is a greeting, return the Query unchanged.\n"
                "- Output ONLY the rewritten search query text, nothing else.\n\n"
                "Example Input Query: what exercise on day 2?\n"
                "Example Output: Day 2 workout exercises routine"
            ),
        ),
        ChatMessage(
            role=MessageRole.USER,
            content="Conversational History:\n{history}\n\nQuery: {query}\nRewritten Search Query:",
        ),
    ]
)
