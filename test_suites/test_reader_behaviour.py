from pathlib import Path
from app.ingestion.doc_loader import DocumentLoader
from tenacity import RetryError

loader = DocumentLoader()

for path in sorted(Path("misc/storage").iterdir()):

    if not path.is_file():
        continue

    print(f"\n{'=' * 50}")
    print(f"File: {path.name}")

    try:
        reader = loader.get_reader(path)

        print(f"Reader: {type(reader).__name__}")

        documents = reader.load_data(file=path)

        print("Parsing successful")
        print(f"Document count: {len(documents)}")

        for i, doc in enumerate(documents, start=1):
            print(f"Document {i}:")
            print(f"Metadata: {doc.metadata}")
            print(f"Text length: {len(doc.text)}")
            print(f"Usable text: {bool(doc.text.strip())}")
            print(f"Raw text: {doc.text[:200]!r}")

    except RetryError as e:
        original_error = e.last_attempt.exception()

        print("Parsing failed after retries")
        print(f"Wrapper: {type(e).__name__}")
        print(f"Attempts: {e.last_attempt.attempt_number}")

        print(f"Original module: {type(original_error).__module__}")
        print(f"Original type: {type(original_error).__name__}")
        print(f"Original message: {original_error}")

    except Exception as e:
        print("Parsing failed")
        print(f"Exception module: {type(e).__module__}")
        print(f"Exception type: {type(e).__name__}")
        print(f"Message: {e}")