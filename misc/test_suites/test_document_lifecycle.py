from types import SimpleNamespace

from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo

from app.services.file_handling.document_lifecycle import DocumentLifecycle


class FakeVectorStore:
    def __init__(self, nodes):
        self.nodes = nodes
        self.deleted = []

    def get_nodes(self, filters=None):
        return self.nodes

    def delete(self, node_id):
        self.deleted.append(node_id)


class FakeDocstore:
    def __init__(self, hashes=None):
        self.hashes = hashes or {}
        self.deleted = []

    def delete_document(self, node_id, raise_error=True):
        self.deleted.append(node_id)

    def get_document_hash(self, node_id):
        return self.hashes.get(node_id)


def test_delete_document_removes_unique_parent_units_and_registry(monkeypatch):
    nodes = [
        TextNode(
            id_="chunk-1",
            text="A",
            metadata={"logical_doc_id": "test.pdf"},
            relationships={
                NodeRelationship.SOURCE: RelatedNodeInfo(node_id="test.pdf:1")
            },
        ),
        TextNode(
            id_="chunk-2",
            text="B",
            metadata={"logical_doc_id": "test.pdf"},
            relationships={
                NodeRelationship.SOURCE: RelatedNodeInfo(node_id="test.pdf:1")
            },
        ),
        TextNode(
            id_="chunk-3",
            text="C",
            metadata={"logical_doc_id": "test.pdf"},
            relationships={
                NodeRelationship.SOURCE: RelatedNodeInfo(node_id="test.pdf:2")
            },
        ),
    ]
    vector_store = FakeVectorStore(nodes)
    docstore = FakeDocstore()
    lifecycle = DocumentLifecycle(vector_store, docstore)

    deleted_registry = []
    monkeypatch.setattr(
        "app.file_handling.document_lifecycle.DocumentRegistry.delete",
        deleted_registry.append,
    )

    lifecycle.delete_document("test.pdf")

    assert sorted(vector_store.deleted) == ["test.pdf:1", "test.pdf:2"]
    assert sorted(docstore.deleted) == ["test.pdf:1", "test.pdf:2"]
    assert deleted_registry == ["test.pdf"]
