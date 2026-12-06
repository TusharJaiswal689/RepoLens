# from sqlalchemy import text
# from app.database.database import engine

# with engine.connect() as connection:
#     print(connection.execute(text("SELECT 1")).scalar())

# from app.database.db_config import Base, engine
# from app.database.conversation_model import ConversationMessage

# Base.metadata.create_all(bind=engine)

# print("Conversation table created or already exists.")

# from app.database.database import ConversationStore

# ConversationStore.save_message("user", "Test message")
# ConversationStore.save_message("assistant", "Test response")

# messages = ConversationStore.get_messages()

# for message in messages:
#     print(message["role"], message["content"])

from app.database.database import ConversationStore

ConversationStore.save_turn(
    user_message="How does hybrid retrieval work?",
    assistant_message="It combines multiple retrieval methods."
)

messages = ConversationStore.get_messages()

for message in messages[-2:]:
    print(message["role"], message["content"])