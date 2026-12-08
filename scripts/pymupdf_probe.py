import pymupdf4llm

from app.core.config import FILE_PATH


pages = pymupdf4llm.to_markdown(str(FILE_PATH), page_chunks=True)

print("Return type:", type(pages))
print("Total pages:", len(pages))

first_page = pages[0]
print("Available keys:", first_page.keys())
print("Metadata:", first_page["metadata"])
print("Extracted text:")
print(first_page["text"])
