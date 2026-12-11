from llama_index.core.llms import ChatMessage, MessageRole

from app.services.retriever.context_selector import select_recent_messages


def test_select_recent_messages_is_bounded_and_starts_at_valid_role():
    history = []
    for index in range(1, 11):
        history.extend(
            [
                ChatMessage(
                    role=MessageRole.USER,
                    content=f"User message {index}. " * 20,
                ),
                ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=f"Assistant response {index}. " * 20,
                ),
            ]
        )

    selected = select_recent_messages(history, token_limit=1000)

    assert selected
    assert len(selected) <= len(history)
    assert selected[0].role != MessageRole.ASSISTANT
    assert selected[-1] is history[-1]
