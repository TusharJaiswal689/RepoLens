from llama_index.core.vector_stores import (
    MetadataFilters,
    ExactMatchFilter
)

from app.ingestion.document_registry import DocumentRegistry


class DocumentLifecycle:

    def __init__(self, vector_store, docstore):
        self.vector_store = vector_store
        self.docstore = docstore

    def get_existing_parent_ids(
        self, logical_doc_id: str
    ) -> set[str]:

        filters = MetadataFilters(
            filters=[
                ExactMatchFilter(
                    key="logical_doc_id",
                    value=logical_doc_id
                )
            ]
        )

        nodes = self.vector_store.get_nodes(
            filters=filters
        )

        return {
            node.ref_doc_id
            for node in nodes
            if node.ref_doc_id is not None
        }

    def delete_parent_units(
        self, parent_ids: set[str]
    ) -> None:

        for parent_id in sorted(parent_ids):

            self.vector_store.delete(parent_id)

            self.docstore.delete_document(
                parent_id,
                raise_error=False
            )

            print(f"Removed document unit: {parent_id}")

    def delete_document(
        self, logical_doc_id: str
    ) -> None:

        parent_ids = self.get_existing_parent_ids(
            logical_doc_id
        )

        self.delete_parent_units(parent_ids)

        DocumentRegistry.delete(logical_doc_id)

        print(f"Deleted logical document: {logical_doc_id}")

    def classify_document_units(self, logical_doc_id: str, documents) -> dict[str, set[str]]:

        existing_ids = self.get_existing_parent_ids(
            logical_doc_id
        )

        incoming_ids = {
            doc.id_ for doc in documents
        }

        inserted = incoming_ids - existing_ids
        removed = existing_ids - incoming_ids

        modified = set()
        unchanged = set()

        for doc in documents:

            if doc.id_ not in existing_ids:
                continue

            stored_hash = self.docstore.get_document_hash(
                doc.id_
            )

            if stored_hash == doc.hash:
                unchanged.add(doc.id_)
            else:
                modified.add(doc.id_)

        return {
            "inserted": inserted,
            "modified": modified,
            "unchanged": unchanged,
            "removed": removed
        }