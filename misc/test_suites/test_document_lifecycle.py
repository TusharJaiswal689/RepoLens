from uuid import uuid4

import pytest
from llama_index.core import Document
from llama_index.core.schema import (
    TextNode,
    NodeRelationship,
    RelatedNodeInfo,
)

from app.services.file_handling.document_lifecycle import DocumentLifecycle


class FakeVectorStore:
    def __init__(self, nodes=None):
        self.nodes = nodes or []
        self.deleted = []

    async def aget_nodes(self, filters=None):
        return self.nodes

    async def adelete(self, node_id):
        self.deleted.append(node_id)


class FakeDocstore:
    def __init__(self, hashes=None):
        self.hashes = hashes or {}
        self.deleted = []

    async def adelete_document(self, node_id, raise_error=True):
        self.deleted.append(node_id)

    async def aget_document_hash(self, node_id):
        return self.hashes.get(node_id)


def parent_node(parent_id):
    return TextNode(
        id_=f"chunk-{parent_id}",
        text="content",
        metadata={"logical_doc_id": "test-doc"},
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=parent_id)
        },
    )


@pytest.mark.asyncio
async def test_delete_document_removes_unique_parent_units(monkeypatch):
    vector_store = FakeVectorStore(
        [
            parent_node("test-doc:1"),
            parent_node("test-doc:1"),
            parent_node("test-doc:2"),
        ]
    )
    docstore = FakeDocstore()
    lifecycle = DocumentLifecycle(vector_store, docstore)

    deleted_registry = []

    async def fake_delete(db, user_id, doc_id):
        deleted_registry.append((user_id, doc_id))

    monkeypatch.setattr(
        "app.services.file_handling.document_lifecycle.DocumentRegistry.delete",
        fake_delete,
    )

    db = object()
    user_id = uuid4()
    doc_id = uuid4()
    await lifecycle.delete_document(db, user_id, doc_id)

    assert sorted(vector_store.deleted) == ["test-doc:1", "test-doc:2"]
    assert sorted(docstore.deleted) == ["test-doc:1", "test-doc:2"]
    assert deleted_registry == [(user_id, doc_id)]


@pytest.mark.asyncio
async def test_classify_document_units_covers_all_lifecycle_states():
    vector_store = FakeVectorStore(
        [
            parent_node("doc:unchanged"),
            parent_node("doc:modified"),
            parent_node("doc:removed"),
        ]
    )
    unchanged = Document(id_="doc:unchanged", text="unchanged")
    modified = Document(id_="doc:modified", text="modified")
    inserted = Document(id_="doc:inserted", text="inserted")
    docstore = FakeDocstore(
        {
            "doc:unchanged": unchanged.hash,
            "doc:modified": "old-hash",
        }
    )
    lifecycle = DocumentLifecycle(vector_store, docstore)

    changes = await lifecycle.classify_document_units(
        uuid4(),
        "doc",
        [unchanged, modified, inserted],
    )

    assert changes == {
        "inserted": {"doc:inserted"},
        "modified": {"doc:modified"},
        "unchanged": {"doc:unchanged"},
        "removed": {"doc:removed"},
    }
