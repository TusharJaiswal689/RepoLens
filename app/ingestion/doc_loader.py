from pathlib import Path
from llama_index.core import Document
from app.ingestion.readers_registry import READERS

class DocumentLoader:

    @staticmethod
    def get_reader(path: Path):
        return READERS[path.suffix.lower()]()

    def load_documents(
        self,
        path: Path,
        topic: str
    ) -> list[Document]:

        reader = self.get_reader(path)
        documents = reader.load_data(file=path)

        for doc in documents:

            doc.metadata.update({
                "source": path.name,
                "document_type": path.suffix.lower(),
                "topic": topic
            })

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