import pymupdf4llm as pd
from app.config import FILE_PATH

# markdown_text = pd.to_markdown(str(FILE_PATH))

# print(type(markdown_text))
# print(markdown_text)

pages = pd.to_markdown(str(FILE_PATH), page_chunks= True)

print("Return type:", type(pages))
print("Total pages:", len(pages))

first_page = pages[0]

print("\n--- AVAILABLE KEYS ---")
print(first_page.keys())

print("\n--- METADATA ---")
print(first_page["metadata"])

print("\n--- EXTRACTED TEXT ---")
print(first_page["text"])