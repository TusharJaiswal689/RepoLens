from uuid import uuid4

import pytest

from app.database.ops.conversation import ConversationStore
from app.core.db_config import SessionLocal
from app.database.models.conversation_model import ConversationMessage


@pytest.mark.integration
def test_save_turn_and_retrieve_messages():
    marker = f"pytest-{uuid4().hex}"

    try:
        ConversationStore.save_turn(
            user_message=f"{marker}-user",
            assistant_message=f"{marker}-assistant",
        )

        messages = ConversationStore.get_messages()
        relevant = [
            message
            for message in messages
            if marker in message["content"]
        ]

        assert [message["role"] for message in relevant] == ["user", "assistant"]
    finally:
        with SessionLocal() as session:
            test_messages = session.query(ConversationMessage).filter(
                ConversationMessage.content.contains(marker)
            ).all()
            for message in test_messages:
                session.delete(message)
            session.commit()
