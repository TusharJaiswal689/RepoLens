
import hashlib
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter, MarkdownNodeParser
from llama_index.core.ingestion import (
    IngestionPipeline as LlamaIngestionPipeline,
    IngestionCache,
    DocstoreStrategy
)
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

from app.dependency import Dependencies
from app.config import FILE_PATH, CACHE_PATH
from app.ingestion.file_validation import FileValidation, FileValidationError
from app.ingestion.doc_loader import DocumentLoader
from app.ingestion.chunking import DocumentChunker
from app.evaluation.chunking_diagnostics import chunking_diagnostics
from app.ingestion.metadata import MetadataValidationError
from app.ingestion.document_registry import DocumentRegistry
from app.ingestion.document_lifecycle import DocumentLifecycle

class NoUsableContentError(Exception):
    pass

class IngestionPipeline:

    def __init__(self):
        validator = FileValidation()
        self.file_path = validator.validate_file(FILE_PATH)
        self.document_id = DocumentLoader.get_document_id(self.file_path)
        
        self.chunk_size = 250
        self.chunk_overlap = 50
        self.current_hash = None

        self.embed_model = Dependencies.get_embed_model()
        self.vector_store = Dependencies.get_vector_store()
        self.docstore = Dependencies.get_docstore()
        self.lifecycle = DocumentLifecycle(self.vector_store, self.docstore)

        self.index = self.return_unchanged_index()

        if self.index is not None:
            print("--- INGESTION SKIPPED---")
            return
        
        print("--- INITIALIZING THE PIPELINE ---\n")

        self.splitter = DocumentChunker(
            sentence_splitter=SentenceSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                include_metadata=True,
            ),
            markdown_parser=MarkdownNodeParser(
                include_metadata=True,
            ),
            structure_aware=True,
        )

        self.cache = self.get_cache()
        
        documents = self.loader()
        self.index = self.ingest(documents)

        print("--- INGESTION COMPLETED ---")


    # ====== STATICMETHODS ======

    @staticmethod
    def get_cache():
        if CACHE_PATH.exists() and CACHE_PATH.stat().st_size > 0:
            return IngestionCache.from_persist_path(persist_path=str(CACHE_PATH))
        return IngestionCache()
    
    @staticmethod
    def clean_pdf(text:str) -> str:
        print("--- CLEANING PDF ---\n")
        # text = re.sub(r"^\s*[•*▪-]+\s*$", "", text, flags=re.MULTILINE)
        # text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def get_current_hash(file_path : Path):
        print("--- CALCULATING HASH ---\n")
        content = file_path.read_bytes()
        return hashlib.sha256(content).hexdigest()

    #====== INGESTION PIPELINE ======
    def get_existing_nodes(self):
        filters = MetadataFilters(
            filters=[
                ExactMatchFilter(
                    key="logical_doc_id",
                    value=self.document_id
                )
            ]
        )

        nodes = self.vector_store.get_nodes(filters=filters)

        return [node.node_id for node in nodes]

    def return_unchanged_index(self):
        print("--- CHECKING FOR CHANGES IN INDEX ---\n")

        self.current_hash = self.get_current_hash(self.file_path)
        stored_hash = DocumentRegistry.get_hash(self.document_id)

        existing_nodes = self.get_existing_nodes()

        print(f"Current hash: {self.current_hash}")
        print(f"Stored hash: {stored_hash}")
        print(f"Hashes match: {self.current_hash == stored_hash}")
        print(f"Existing vector nodes: {len(existing_nodes)}")

        if existing_nodes and self.current_hash == stored_hash:
            print("Documents unchanged. Skipping ingestion.\n")

            return Dependencies.get_index(
                vector_store=self.vector_store,
                embed_model=self.embed_model
            )

        return None

    def get_stale_parent_ids(self, documents) -> set[str]:
        existing_ids = self.lifecycle.get_existing_parent_ids(
            self.document_id
        )

        incoming_ids = {
            doc.id_
            for doc in documents
        }

        return existing_ids - incoming_ids
    
    def loader(self):

        print("--- LOADING DOCUMENT ---\n")

        topic = input(f"Topic for {self.file_path.name}: ")

        loader = DocumentLoader()
        documents = loader.load_documents(self.file_path, topic)

        usable_documents = []
        skipped_units = []

        for i, doc in enumerate(documents, start=1):

            unit_number = doc.metadata.get("page_number", i)

            doc.id_ = f"{self.document_id}:{unit_number}"

            if doc.metadata["document_type"] == ".pdf":
                doc.set_content(self.clean_pdf(doc.text))

            if doc.text.strip():
                usable_documents.append(doc)
            else:
                skipped_units.append(unit_number)

        total_chars = sum(
            len(doc.text) for doc in usable_documents
        )

        print("\n--- EXTRACTION SUMMARY ---")
        print(f"Source: {self.file_path.name}")
        print(f"Extracted units: {len(documents)}")
        print(f"Usable units: {len(usable_documents)}")
        print(f"Skipped units: {len(skipped_units)}")
        print(f"Extracted characters: {total_chars}")

        if skipped_units:
            print(f"Skipped unit numbers: {skipped_units}")

        if not usable_documents:
            raise NoUsableContentError(
                f"No usable text found in {self.file_path.name}"
            )

        print("------ DOCUMENT LOADED ------\n")

        # for doc in usable_documents:
        #     print(f"\nDocument ID: {doc.id_}")
        #     print(f"Metadata: {doc.metadata}")
        #     print(doc.text)

        return usable_documents
        

    def ingest(self, documents):
        print("------ EXECUTING INGESTION PIPELINE ------\n")

        pipeline = LlamaIngestionPipeline(
            transformations=[
                self.splitter,
                self.embed_model
            ],
            vector_store=self.vector_store,
            docstore=self.docstore,
            cache= self.cache,
            docstore_strategy=DocstoreStrategy.UPSERTS
        )

        changes = self.lifecycle.classify_document_units(
            self.document_id,
            documents
        )

        stale_parent_ids = changes["removed"]

        nodes = pipeline.run(
            documents=documents,
            show_progress=True
        )
        self.lifecycle.delete_parent_units(stale_parent_ids)

        # chunking_diagnostics(
        #     nodes=nodes,
        #     strategy=(
        #         "Format-specific chunking"
        #         if self.splitter.structure_aware
        #         else "SentenceSplitter"
        #     ),
        #     chunk_size=self.chunk_size,
        #     sample_size=2,
        # )

        CACHE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        pipeline.cache.persist(persist_path=str(CACHE_PATH))

        DocumentRegistry.save_hash(
            self.document_id,
            self.current_hash
        )

        print("\nDOCUMENT LIFECYCLE SUMMARY")
        print("-" * 30)

        for category, parent_ids in changes.items():
            print(f"{category.capitalize()} units: {len(parent_ids)}")

        print(f"Processed chunks: {len(nodes)}")
        print("-" * 30)

        return Dependencies.get_index(
            vector_store=self.vector_store,
            embed_model=self.embed_model
        )

if __name__=="__main__":
    try:
        ingestion = IngestionPipeline()

    except FileValidationError as e:
        print(f"File validation failed [{e.code.value}]: {e.message}")
        raise SystemExit(1)
    
    except FileNotFoundError as e:
        print(f"File error: {e}")
        raise SystemExit(1)

    except PermissionError as e:
        print(f"Permission error: {e}")
        raise SystemExit(1)

    except NoUsableContentError as e:
        print(f"Content validation failed: {e}")
        raise SystemExit(1)
    
    except MetadataValidationError as e:
        print(f"Metadata validation failed: {e}")
        raise SystemExit(1)
    
    except Exception as e:
        print(f"Ingestion failed [{type(e).__name__}]: {e}")
        raise SystemExit(1)