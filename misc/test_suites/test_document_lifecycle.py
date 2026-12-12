from uuid import uuid4

import pytest
from llama_index.core import Document
from llama_index.core.schema import (
    TextNode,
    NodeRelationship,
    RelatedNodeInfo,
)
from llama_index.core.vector_stores import ExactMatchFilter

from app.services.file_handling.document_lifecycle import DocumentLifecycle


class FakeVectorStore:
    def __init__(self, nodes=None):
        self.nodes = nodes or []
        self.deleted = []
        self.filters = []

    async def aget_nodes(self, filters=None):
        self.filters.append(filters)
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


def parent_node(parent_id, logical_doc_id, user_id):
    return TextNode(
        id_=f"chunk-{parent_id}",
        text="content",
        metadata={
            "logical_doc_id": logical_doc_id,
            "user_id": str(user_id),
        },
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=parent_id)
        },
    )


@pytest.mark.asyncio
async def test_delete_document_removes_unique_parent_units(monkeypatch):
    user_id = uuid4()
    doc_id = uuid4()
    logical_doc_id = str(doc_id)
    vector_store = FakeVectorStore(
        [
            parent_node(f"{logical_doc_id}:1", logical_doc_id, user_id),
            parent_node(f"{logical_doc_id}:1", logical_doc_id, user_id),
            parent_node(f"{logical_doc_id}:2", logical_doc_id, user_id),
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
    await lifecycle.delete_document(db, user_id, doc_id)

    expected_parent_ids = [f"{logical_doc_id}:1", f"{logical_doc_id}:2"]
    assert sorted(vector_store.deleted) == expected_parent_ids
    assert sorted(docstore.deleted) == expected_parent_ids
    assert deleted_registry == [(user_id, doc_id)]
    assert [
        (filter_.key, filter_.value)
        for filter_ in vector_store.filters[0].filters
        if isinstance(filter_, ExactMatchFilter)
    ] == [
        ("user_id", str(user_id)),
        ("logical_doc_id", logical_doc_id),
    ]


@pytest.mark.asyncio
async def test_classify_document_units_covers_all_lifecycle_states():
    vector_store = FakeVectorStore(
        [
            parent_node("doc:unchanged", "doc", str(uuid4())),
            parent_node("doc:modified", "doc", str(uuid4())),
            parent_node("doc:removed", "doc", str(uuid4())),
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
