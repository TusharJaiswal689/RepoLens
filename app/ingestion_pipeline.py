import re
import hashlib
import json
from pathlib import Path
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore

EMBED_MODEL = "nomic-embed-text"
FILE_PATH = Path("app/test_docs/OOPs_revision.pdf")
HASH_FILE = Path("app/document_hashes.json")
CHROMA_PATH = Path("app/chromadb")

class IngestionPipeline:

    def __init__(self):
        self.pdf_path = FILE_PATH
        self.chunk_size = 250
        self.chunk_overlap = 50
        self.embed_model = OllamaEmbedding(model_name=EMBED_MODEL)
        self.current_hash = None

        (
            self.collection,
            self.vector_store,
            self.storage_context
        ) = self.get_storage()
            
        self.index = self.return_unchanged_index()
        if self.index is not None:
            print("--- Files unchanged. Finished Ingestion ---")
            return
        
        print("Changes found. ")
        print("--- INITIALIZING THE PIPELINE ---\n")
        documents = self.loader(self.pdf_path)
        nodes = self.chunker(documents)
        self.delete_existing_document()
        self.index = self.indexer(nodes)

    @staticmethod
    def get_storage():
        print("--- GETTING PERSISTENT STORAGE ---\n")
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_or_create_collection("90DayGym")
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        return collection, vector_store, storage_context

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
    def calculate_hash(file_path : Path):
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

    def get_existing_nodes(self):
        return self.collection.get(
            where={"source" : self.pdf_path.name},
            include=[]
        )["ids"]

    def return_unchanged_index(self):
        print("--- CHECKING FOR CHANGES IN INDEX ---")
        self.current_hash = self.calculate_hash(self.pdf_path)
        stored_hash = self.get_stored_hash(self.pdf_path.name)

        if self.get_existing_nodes() and self.current_hash == stored_hash:
                print("Documents unchanged. Skipping ingestion.\n")

                return 1
        return None

    def delete_existing_document(self):
        existing_ids = self.get_existing_nodes()

        if not existing_ids:
            print("No existing vectors found.")
            return
        
        self.collection.delete(ids=existing_ids)
        print(
            f"Deleted: {len(existing_ids)}"
            f"Old vectors for {self.pdf_path.name}"
        )

    def loader(self, file: Path):
        print("--- LOADING THE PDF FILE ---\n")
        reader = PDFReader()
        pdf_pages = reader.load_data(file=file)
        print("--- FILE LOADED ---\n")

        print("--- CLEANING PDF ---\n")
        cleaned_pages = [self.clean_pdf(doc.text) for doc in pdf_pages]
        full_pdf = "\n".join(cleaned_pages)

        return Document(
            text=full_pdf,
            id_=self.pdf_path.name,
            metadata= self.get_metadata(self.pdf_path)
        )

    def chunker(self, document: Document):
        print("--- CHUNKING FILE ---\n")
        splitter = SentenceSplitter(
            chunk_size= self.chunk_size,
            chunk_overlap= self.chunk_overlap
        )

        return splitter.get_nodes_from_documents([document])

    def indexer(self, nodes):
        print("--- INDEXING PDF ---")
        VectorStoreIndex(
            nodes=nodes,
            embed_model=self.embed_model,
            storage_context=self.storage_context,
            show_progress=True
        )
        print("--- INDEXING COMPLETED ---\n")

        self.save_hash(self.pdf_path.name, self.current_hash)

        return 1

# IngestionPipeline()