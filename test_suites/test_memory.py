
from llama_index.core.memory import Memory
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.utils import get_tokenizer

from app.retriever.context_selector import select_recent_messages


# Simulate startup history
history = []

for i in range(1, 11):
    history.append(
        ChatMessage(
            role=MessageRole.USER,
            content=f"User message {i}. " * 20
        )
    )
    history.append(
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=f"Assistant response {i}. " * 20
        )
    )

# Apply startup selection
selected_history = select_recent_messages(
    history,
    token_limit=1000
)

memory = Memory.from_defaults(
    chat_history=selected_history,
    token_limit=1000
)


def show_memory(label):
    active = memory.get()
    all_messages = memory.get_all()

    tokenizer = get_tokenizer()
    active_tokens = sum(
        len(tokenizer(message.content or ""))
        for message in active
    )

    print(f"\n--- {label} ---")
    print("Active messages:", len(active))
    print("All messages:", len(all_messages))
    print("Active tokens:", active_tokens)

    if active:
        print("Oldest active:", active[0].content[:50])
        print("Newest active:", active[-1].content[:50])


show_memory("After startup")


# Simulate three new conversation turns
for i in range(11, 14):
    memory.put(
        ChatMessage(
            role=MessageRole.USER,
            content=f"User message {i}. " * 20
        )
    )

    memory.put(
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=f"Assistant response {i}. " * 20
        )
    )

    show_memory(f"After turn {i}")
