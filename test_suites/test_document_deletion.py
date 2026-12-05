from app.dependency import Dependencies
from app.ingestion.document_lifecycle import DocumentLifecycle


lifecycle = DocumentLifecycle(
    Dependencies.get_vector_store(),
    Dependencies.get_docstore()
)

lifecycle.delete_document("lifecycle_test.pdf")