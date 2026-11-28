import re
import hashlib
import json
from pathlib import Path

from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.ingestion import (
    IngestionPipeline as LlamaIngestionPipeline,
    IngestionCache,
    DocstoreStrategy
)

from app.dependency import Dependencies
from app.config import FILE_PATH, HASH_FILE, CACHE_PATH, DOCSTORE_PATH
from app.ingestion.file_validation import FileValidation, FileValidationError


class IngestionPipeline:

    def __init__(self):
        validator = FileValidation()
        self.pdf_path = validator.validate_file(FILE_PATH)
        
        self.chunk_size = 250
        self.chunk_overlap = 50
        self.current_hash = None

        self.embed_model = Dependencies.get_embed_model()
        self.collection, self.vector_store = Dependencies.get_storage()

        self.index = self.return_unchanged_index()

        if self.index is not None:
            print("--- INGESTION SKIPPED---")
            return
        
        print("--- INITIALIZING THE PIPELINE ---\n")

        self.splitter = SentenceSplitter(chunk_size= self.chunk_size, chunk_overlap= self.chunk_overlap)
        self.docstore = self.get_docstore()
        self.cache = self.get_cache()
        
        documents = self.loader()
        self.index = self.ingest(documents)

        print("--- INGESTION COMPLETED ---")

    # ====== STATICMETHODS ======
    @staticmethod
    def get_docstore():
        if DOCSTORE_PATH.exists() and DOCSTORE_PATH.stat().st_size > 0:
            return SimpleDocumentStore.from_persist_path(persist_path=str(DOCSTORE_PATH))
        return SimpleDocumentStore()

    @staticmethod
    def get_cache():
        if CACHE_PATH.exists() and CACHE_PATH.stat().st_size > 0:
            return IngestionCache.from_persist_path(persist_path=str(CACHE_PATH))
        return IngestionCache()
    
    @staticmethod
    def clean_pdf(text:str) -> str:
        print("--- CLEANING PDF ---\n")
        text = re.sub(r"^\s*[•*▪-]+\s*$", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def get_metadata(path: Path):
        print("--- GETTING METADATA ---\n")

        topic = input(f"Topic for {path.name}: ")

        return {
            "source" : path.name,
            "document_type" : path.suffix,
            "topic" : topic
        }

    @staticmethod
    def get_current_hash(file_path : Path):
        print("--- CALCULATING HASH ---\n")
        content = file_path.read_bytes()
        return hashlib.sha256(content).hexdigest()

    @staticmethod
    def get_stored_hash(source_id: str) -> str | None:
        print("--- GETTING STORED HASH ---\n")
        if not HASH_FILE.exists():
            return None
        hashes = json.loads(HASH_FILE.read_text())
        return hashes.get(source_id)

    @staticmethod
    def save_hash(source_id: str, new_hash: str):
        print("--- SAVING HASH ---\n")
        if HASH_FILE.exists():
            hashes = json.loads(HASH_FILE.read_text())
        else:
            hashes = {}
        hashes[source_id] = new_hash

        HASH_FILE.parent.mkdir(
            parents= True,
            exist_ok= True
        )

        HASH_FILE.write_text(json.dumps(hashes, indent=40))
        print("--- HASH SAVED ---\n")

    #====== INGESTION PIPELINE ======
    def get_existing_nodes(self):
        return self.collection.get(
            where={"source" : self.pdf_path.name},
            include=[]
        )["ids"]

    def return_unchanged_index(self):
        print("--- CHECKING FOR CHANGES IN INDEX ---\n")

        self.current_hash = self.get_current_hash(self.pdf_path)
        stored_hash = self.get_stored_hash(self.pdf_path.name)

        if self.get_existing_nodes() and self.current_hash == stored_hash:
            print("Documents unchanged. Skipping ingestion.\n")

            return Dependencies.get_index(
                vector_store=self.vector_store,
                embed_model=self.embed_model
            )

        return None
    
    def loader(self):
        print("--- LOADING THE PDF FILE ---\n")
        reader = PDFReader()
        pdf_pages = reader.load_data(file=self.pdf_path)

        if not pdf_pages or not any(page.text.strip() for page in pdf_pages):
            raise ValueError(
                f"No readable text found in {self.pdf_path.name}"
            )

        metadata = self.get_metadata(self.pdf_path)
        print("--- FILE LOADED ---\n")

        for i, page in enumerate(pdf_pages, start=1):
            page.set_content(self.clean_pdf(page.text))
            page.id_ = f"{self.pdf_path.name}:{i}"
            page.metadata.update({
                **metadata,
                "page_number": i
            })

        return pdf_pages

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

        nodes = pipeline.run(
            documents=documents,
            show_progress=True
        )

        DOCSTORE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        CACHE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        pipeline.docstore.persist(persist_path=str(DOCSTORE_PATH))

        pipeline.cache.persist(persist_path=str(CACHE_PATH))

        self.save_hash(
            self.pdf_path.name,
            self.current_hash
        )

        print(f"Processed {len(nodes)} nodes.")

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

    except Exception as e:
        print(f"Ingestion failed [{type(e).__name__}]: {e}")
        raise SystemExit(1)

    # retriever = ingestion.index.as_retriever(similarity_top_k=3)

    # results = retriever.retrieve("What exercises should I do on Day 1?")

    # for result in results:
    #     print(f"NODE ID: {result.node.node_id}")
    #     print(f"REF DOC ID: {result.node.ref_doc_id}")
    #     print(f"SCORE: {result.score}")
    #     print(f"TEXT: {result.node.text}\n")