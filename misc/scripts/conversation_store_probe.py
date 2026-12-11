from uuid import uuid4

from app.database.ops.conversation import ConversationStore


marker = f"probe-{uuid4().hex}"
ConversationStore.save_turn(
    user_message=f"{marker}: How does hybrid retrieval work?",
    assistant_message=f"{marker}: It combines dense and sparse retrieval.",
)

print("Last conversation messages:")
for message in ConversationStore.get_messages()[-2:]:
    print(message["role"], message["content"])
