from pathlib import Path
from llama_index.readers.file import MarkdownReader

from app.ingestion.readers_registry import TextReader

path = Path("app/data/test.md")

readers = {
    "TextReader": TextReader(),
    "MarkdownReader": MarkdownReader()
}

for name, reader in readers.items():
    documents = reader.load_data(file=path)

    print(f"\n{'=' * 50}")
    print(name)
    print(f"Document count: {len(documents)}")
    print(f"{'=' * 50}")

    for i, doc in enumerate(documents, start=1):

        print(f"\n--- Document {i} ---")
        print(f"Metadata: {doc.metadata}")
        print(f"Content length: {len(doc.text)}")
        print("\nContent:")
        print(doc.text)