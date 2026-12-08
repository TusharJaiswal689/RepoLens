from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.ollama import Ollama

llm = Ollama(model="qwen2.5:3b", temperature=0, request_timeout=120.0)

memory = ChatMemoryBuffer.from_defaults(token_limit=500)

memory.put(
    ChatMessage(role=MessageRole.USER, content="My favourite language is Python.")
)
memory.put(
    ChatMessage(
        role=MessageRole.ASSISTANT,
        content="Python is a great programming language.",
    )
)

print("Active history:", memory.get())
print("All history:", memory.get_all())
