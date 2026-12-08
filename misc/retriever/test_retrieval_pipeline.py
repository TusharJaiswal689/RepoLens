from llama_index.core import get_response_synthesizer
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.chat_engine import SimpleChatEngine
from llama_index.core.memory import ChatMemoryBuffer, Memory
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.ollama import Ollama
from llama_index.core import PromptTemplate

# reranker = SentenceTransformerRerank(
#     model="qwen2.5:3b",
#     top_n = 2,
#     device="cpu",
#     keep_retrieval_score=True
# )

qa_template = PromptTemplate(
    """
    You are a document-based assistant.

    Answer the question using only the provided context.
    If the context is insufficient, say that you do not
    have enough information.

    Context:
    {context_str}

    Question:
    {query_str}

    Answer:
    """
)

refine_template = PromptTemplate(
    """
    Question:
    {query_str}

    Existing answer:
    {existing_answer}

    Additional context:
    {context_msg}

    Refine the existing answer using the additional
    context if relevant.

    Do not introduce unsupported information.
    If the additional context is irrelevant,
    retain the existing answer.

    Answer:
    """
)

llm = Ollama(
    model="qwen2.5:3b",
    temperature=0,
    request_timeout=120.0
)

nodes = [
    NodeWithScore(
        node=TextNode(
            text="Java supports object-oriented programming."
        ),
        score=0.9
    ),
    NodeWithScore(
        node=TextNode(
            text="Java supports multithreading."
        ),
        score=0.8
    )
]

synthesizer = get_response_synthesizer(
    llm=llm,
    response_mode="compact",
    text_qa_template=qa_template,
    refine_template=refine_template
)

# prompts = synthesizer.get_prompts()

# for name, prompt in prompts.items():
#     print(name)
#     print(prompt.get_template())
#     print()

# ====== RESPONSE MODES ======
"""
refine: LLM generates an initial answer using the first chunk and progressively refines that answer using subsequent chunks.
    Advantages: Can process context that does not fit into a single prompt.
    Disadvantages: Multiple sequential LLM calls, higher latency and potential propagation of mistakes from earlier answers.

compact: Attempts to pack as much retrieved context as possible into the available prompt space, else follows refine approach.
    Advantages: Fewer LLM calls than refine when multiple chunks fit together.
    Disadvantages: Larger prompts and possible sequential refinement when context is large.

tree_summarize: Recursively generates responses from each chunks and combines them layer by layer into a final answer.
    Advantages: Useful for summarizing large documents and combining information from many chunks.
    Disadvantages: Multiple LLM calls and potential loss of fine-grained information during summarization.
"""
# response = synthesizer.synthesize(
#     query="Who invented Python?",
#     nodes=nodes
# )

# print(type(response))
# print(f"Answer: {response.response}")
# print("Source nodes:")

# for node in response.source_nodes:
#     print(f"Text: {node.node.text}")
#     print(f"Score: {node.score}")
#     print()


# query_engine = RetrieverQueryEngine.from_args(
#     # retriever=hybrid_retriever,
#     node_postprocessors=[reranker],
#     llm=llm,
#     response_mode="compact",
#     text_qa_template=qa_template,
#     refine_template=refine_template
# )

"""
RequestQueryEngine is bad at handling query rewriting.
It would involve seaprating retrieval and synthesis to make it work.
It also doesnt maintain history inherently. ChatEngine is prefered for this reason.
"""

# response = query_engine.query("Who invented Python?") 

# ====== ChatEngine ======
chat_engine = SimpleChatEngine.from_defaults(
    llm=llm
)

response = chat_engine.chat("My favourite programming language is python.")

print(response)

response = chat_engine.chat("What is my favourite programming language?")

print(response)

chat_engine.reset() # <- resets chat_history can also use with index: index.as_chat_engine(chat_mode="context", llm=llm)
'''
chat_mode options:
1) simple = Conversation without retrieval
2) context = Retrieval with conversation history
3) condense_question = Rewrite follow up question before querying
4) condense_plus_context = Query rewriting, retrieval and history-aware generation
'''

# ====== ChatMemoryBuffer ======

memory = ChatMemoryBuffer.from_defaults(token_limit=500)

# memory = Memory.from_defaults(session_id="session_1", token_limit=1000) <- Newer memory abstraction of LlamaIndex

memory.put( #<Adds chat to memory buffer
    ChatMessage(
        role=MessageRole.USER,
        content="My favourite language is Python."
    )
)

memory.put(
    ChatMessage(
        role=MessageRole.ASSISTANT,
        content="Python is a great programming language."
    )
)

memory.get() # <- returns chats withing assigned token limit
memory.get_all() # <- returns all chat regardless of token limit
memory.reset() # <- clears the memory buffer.

'''
adding memory to chat_engine:

chat_engine = index.as_chat_engine(
    llm=llm,
    mode="context",
    memory=memory
)


Component               |       Responsibility
ChatStore               |       Stores conversation messages
ChatEngine              |       Uses and updates memory during conversations
ChatMemoryBuffer        |	    Recent history within a token budget
ChatSummaryMemoryBuffer	|       Summarizes older conversation history
Memory	                |       Newer abstraction supporting short-term and configurable long-term memory

By default, ChatMemoryBuffer uses an in-memory chat store.
Conversation history is therefore lost when the application restarts unless persistence is configured.
'''