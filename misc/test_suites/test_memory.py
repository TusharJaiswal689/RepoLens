from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import Memory
from llama_index.core.utils import get_tokenizer

from app.services.retriever.context_selector import select_recent_messages


def test_selected_history_and_memory_respect_token_budget():
    history = [
        ChatMessage(
            role=MessageRole.USER if index % 2 == 0 else MessageRole.ASSISTANT,
            content=f"Message {index}. " * 40,
        )
        for index in range(20)
    ]

    selected = select_recent_messages(history, token_limit=500)
    memory = Memory.from_defaults(chat_history=selected, token_limit=500)

    tokenizer = get_tokenizer()
    active_tokens = sum(
        len(tokenizer(message.content or "")) for message in memory.get()
    )

    assert memory.get_all() == selected
    assert active_tokens <= 500
