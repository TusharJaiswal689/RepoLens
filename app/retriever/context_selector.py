
from llama_index.core.utils import get_tokenizer
from llama_index.core.llms import ChatMessage, MessageRole


def select_recent_messages(
    messages: list[ChatMessage],
    token_limit: int = 1000,
    chat_history_token_ratio: float = 0.7
) -> list[ChatMessage]:

    tokenizer = get_tokenizer()
    budget = int(token_limit * chat_history_token_ratio)

    selected = []
    token_count = 0

    for message in reversed(messages):
        message_tokens = len(
            tokenizer(message.content or "")
        )

        if selected and token_count + message_tokens > budget:
            break

        selected.append(message)
        token_count += message_tokens

        if token_count > budget:
            break

    selected.reverse()

    # Avoid starting the context with an orphaned assistant response.
    if (
        len(selected) > 1
        and selected[0].role in (
            MessageRole.ASSISTANT,
            MessageRole.TOOL
        )
    ):
        selected.pop(0)

    return selected
