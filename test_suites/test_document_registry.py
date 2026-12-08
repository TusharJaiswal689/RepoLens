from uuid import uuid4

from app.database.ops.document_registry import DocumentRegistry

document_id = f"registry_test_{uuid4().hex}.txt"

try:
    # Test 1: Nonexistent document
    assert DocumentRegistry.get_hash(document_id) is None
    print("Missing document lookup: PASS")

    # Test 2: Insert
    DocumentRegistry.save_hash(document_id, "test_hash_1")

    assert DocumentRegistry.get_hash(document_id) == "test_hash_1"
    print("Hash insertion: PASS")

    # Test 3: Update
    DocumentRegistry.save_hash(document_id, "test_hash_2")

    assert DocumentRegistry.get_hash(document_id) == "test_hash_2"
    print("Hash update: PASS")

    # Test 4: Delete
    DocumentRegistry.delete(document_id)

    assert DocumentRegistry.get_hash(document_id) is None
    print("Document deletion: PASS")

    # Test 5: Repeated deletion
    DocumentRegistry.delete(document_id)
    print("Repeated deletion: PASS")

finally:
    DocumentRegistry.delete(document_id)

print("\nALL REGISTRY TESTS PASSED")