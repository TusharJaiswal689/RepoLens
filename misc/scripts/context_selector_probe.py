from llama_index.core.llms import ChatMessage, MessageRole

from app.services.retriever.context_selector import select_recent_messages


history = []
for index in range(1, 11):
    history.append(
        ChatMessage(
            role=MessageRole.USER,
            content=f"User message {index}. " * 20,
        )
    )
    history.append(
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=f"Assistant response {index}. " * 20,
        )
    )

selected = select_recent_messages(history)
print("Original messages:", len(history))
print("Selected messages:", len(selected))

for message in selected:
    print(message.role.value, message.content[:60])
