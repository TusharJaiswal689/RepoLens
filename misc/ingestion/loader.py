# import sys
import re
from pathlib import Path
from llama_index.core import Document
# from llama_index.core import SimpleDirectoryReader
from llama_index.readers.file import PDFReader

# doc = Document(
#     text="Employees receive 20 days of annual leave",
#     metadata={"source": "hr_policy"}
# )

# print(type(doc))
# print(doc.text)
# print(doc.metadata)

# document = SimpleDirectoryReader(
#     input_files=["test/test_docs/hr_policy.txt"]
# ).load_data(show_progress=True)

# document = SimpleDirectoryReader(
#     input_dir="test",
#     recursive=True,
#     required_exts=[".txt",".pdf",".md"]
# ).load_data()

# print(len(document))
# print(type(document))
# print(document[0])
# for doc in document:
#     print(doc.metadata.get("file_name"))
#     print(doc.text[:50])

def clean_pdf(text: str) -> str:
    text = re.sub(r"^\s*[•\-\*▪]+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def get_metadata(file_path):
    path = Path(file_path)

    return {
        "source" : path.name,
        "document_type" : path.suffix,
        "topic" : "Gym"
    }

reader = PDFReader()
pdf_pages = reader.load_data(file="app/data/phase_2_2_test.pdf")

# print(sys.getsizeof(pdf_pages))
# print(type(pdf_pages))
# for page in pdf_pages:
#     print(f"DOC ID: {page.id_}")
#     print(page.text)
#     print("\n\n")

cleaned_pages = [clean_pdf(doc.text) for doc in pdf_pages]
full_pdf = "\n".join(cleaned_pages)

merged_doc = Document(
    text=full_pdf,
    metadata= get_metadata("phase_2_2_test.pdf")
)

# print(f"Total Pages merged: {len(pdf_pages)}")
# print(f"Total characters: {len(merged_doc.text)}")

# print(merged_doc.__repr__())
# print(type(merged_doc))

# print(merged_doc.id_)
# print(merged_doc.metadata)
# print("\n\n")
# print(merged_doc.text)