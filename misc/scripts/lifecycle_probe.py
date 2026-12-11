from app.core.dependency import Dependencies
from app.services.file_handling.document_lifecycle import DocumentLifecycle


vector_store = Dependencies.get_vector_store()
docstore = Dependencies.get_docstore()
lifecycle = DocumentLifecycle(vector_store, docstore)

logical_doc_id = "lifecycle_test.pdf"
parent_ids = lifecycle.get_existing_parent_ids(logical_doc_id)

print(f"Logical document: {logical_doc_id}")
print(f"Existing parent units: {sorted(parent_ids)}")

if input("Delete this document? [y/N]: ").strip().lower() == "y":
    lifecycle.delete_document(logical_doc_id)
