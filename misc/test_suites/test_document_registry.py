from uuid import uuid4

import pytest

from app.database.ops.document_registry import DocumentRegistry


@pytest.fixture
def registry_document_id():
    document_id = f"registry_test_{uuid4().hex}.txt"
    yield document_id
    DocumentRegistry.delete(document_id)


@pytest.mark.integration
def test_document_registry_missing_lookup(registry_document_id):
    DocumentRegistry.delete(registry_document_id)
    assert DocumentRegistry.get_hash(registry_document_id) is None


@pytest.mark.integration
def test_document_registry_insert_and_update(registry_document_id):
    DocumentRegistry.save_hash(registry_document_id, "test_hash_1")
    assert DocumentRegistry.get_hash(registry_document_id) == "test_hash_1"

    DocumentRegistry.save_hash(registry_document_id, "test_hash_2")
    assert DocumentRegistry.get_hash(registry_document_id) == "test_hash_2"


@pytest.mark.integration
def test_document_registry_delete_is_idempotent(registry_document_id):
    DocumentRegistry.save_hash(registry_document_id, "test_hash")
    DocumentRegistry.delete(registry_document_id)
    DocumentRegistry.delete(registry_document_id)

    assert DocumentRegistry.get_hash(registry_document_id) is None