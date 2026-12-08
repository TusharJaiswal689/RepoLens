from pathlib import Path

from llama_index.core import Document

from app.file_handling.readers_registry import READERS
from app.file_handling.metadata import MetadataBuilder

class DocumentLoader:

    @staticmethod
    def get_reader(path: Path):
        return READERS[path.suffix.lower()]()
    
    @staticmethod
    def get_document_id(path: Path) -> str:
        return path.name

    def load_documents(self, path: Path, topic: str) -> list[Document]:

        reader = self.get_reader(path)
        documents = reader.load_data(file=path)

        common_metadata = MetadataBuilder.build_common_metadata(
            path=path,
            document_id=self.get_document_id(path),
            topic=topic
        )

        for doc in documents:
            doc.metadata.update(common_metadata)

        return documents
    
if __name__=="__main__":
    loader = DocumentLoader()

    files = [
        Path("app/data/90DayGym.pdf"),
        Path("app/data/test.md")
    ]

    for file in files:
        documents = loader.load_documents(path=file, topic ="Testing")

        print(f"\nFile: {file.name}")
        print(f"Documents: {len(documents)}")

        for doc in documents:
            print(doc.metadata)
            print(repr(doc.text[:200]))