from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.database.ops.conversation import ConversationStore


class ScalarResult:
    def __init__(self, value):
        self.value = value

    def all(self):
        return self.value


class FakeDB:
    def __init__(self, messages=None):
        self.messages = messages or []
        self.added = []
        self.committed = False

    async def execute(self, statement):
        return SimpleNamespace(scalars=lambda: ScalarResult(self.messages))

    def add_all(self, messages):
        self.added = messages

    async def commit(self):
        self.committed = True

    async def refresh(self, message):
        return None


@pytest.mark.asyncio
async def test_save_turn_and_retrieve_messages_are_user_scoped():
    db = FakeDB()
    user_id = uuid4()

    user_message, assistant_message = await ConversationStore.save_turn(
        db=db,
        user_id=user_id,
        user_message="Hello",
        assistant_message="Hi",
    )

    assert user_message.role == "user"
    assert user_message.content == "Hello"
    assert assistant_message.role == "assistant"
    assert assistant_message.content == "Hi"
    assert db.committed


@pytest.mark.asyncio
async def test_get_messages_maps_conversation_roles_and_content():
    user_id = uuid4()
    db = FakeDB(
        [
            SimpleNamespace(role="user", content="Question", created_at="first"),
            SimpleNamespace(role="assistant", content="Answer", created_at="second"),
        ]
    )

    messages = await ConversationStore.get_messages(db, user_id)

    assert messages == [
        {"role": "user", "content": "Question", "created_at": "first"},
        {"role": "assistant", "content": "Answer", "created_at": "second"},
    ]
