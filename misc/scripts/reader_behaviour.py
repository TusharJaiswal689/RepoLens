from pathlib import Path

from tenacity import RetryError

from app.services.ingestion.doc_loader import DocumentLoader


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

        for index, document in enumerate(documents, start=1):
            print(f"Document {index}:")
            print(f"Metadata: {document.metadata}")
            print(f"Text length: {len(document.text)}")
            print(f"Usable text: {bool(document.text.strip())}")
            print(f"Raw text: {document.text[:200]!r}")
    except RetryError as error:
        original_error = error.last_attempt.exception()
        print("Parsing failed after retries")
        print(f"Wrapper: {type(error).__name__}")
        print(f"Attempts: {error.last_attempt.attempt_number}")
        print(f"Original module: {type(original_error).__module__}")
        print(f"Original type: {type(original_error).__name__}")
        print(f"Original message: {original_error}")
    except Exception as error:
        print("Parsing failed")
        print(f"Exception module: {type(error).__module__}")
        print(f"Exception type: {type(error).__name__}")
        print(f"Message: {error}")
