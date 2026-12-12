from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.database.ops.document_registry import DocumentRegistry


class ScalarResult:
    def __init__(self, value):
        self.value = value

    def first(self):
        return self.value

    def all(self):
        return self.value if isinstance(self.value, list) else [self.value]


class FakeDB:
    def __init__(self, document=None):
        self.document = document
        self.committed = False
        self.merged = None
        self.deleted = None

    async def execute(self, statement):
        return SimpleNamespace(scalars=lambda: ScalarResult(self.document))

    async def merge(self, document):
        self.merged = document
        return document

    async def commit(self):
        self.committed = True

    async def refresh(self, document):
        return None

    async def delete(self, document):
        self.deleted = document


@pytest.mark.asyncio
async def test_registry_upsert_merges_file_hash_metadata():
    db = FakeDB()
    doc_id = uuid4()
    user_id = uuid4()

    document = await DocumentRegistry.upsert_document(
        db=db,
        doc_id=doc_id,
        user_id=user_id,
        filename="test.md",
        file_hash="abc123",
        extra_metadata={"topic": "Testing"},
    )

    assert document.logical_doc_id == doc_id
    assert document.user_id == user_id
    assert document.filename == "test.md"
    assert document.file_hash == "abc123"
    assert document.doc_metadata == {
        "topic": "Testing",
        "file_hash": "abc123",
    }
    assert db.committed


@pytest.mark.asyncio
async def test_registry_get_hash_and_missing_lookup():
    doc_id = uuid4()
    document = SimpleNamespace(
        logical_doc_id=doc_id,
        doc_metadata={"file_hash": "abc123"},
    )

    db = FakeDB(document)
    assert await DocumentRegistry.get_hash(db, uuid4(), doc_id) == "abc123"

    missing_db = FakeDB(None)
    assert await DocumentRegistry.get_hash(missing_db, uuid4(), doc_id) is None
