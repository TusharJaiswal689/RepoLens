import pdfplumber

from app.core.config import FILE_PATH


with pdfplumber.open(FILE_PATH) as pdf:
    print(f"Total Pages: {len(pdf.pages)}")

    page = pdf.pages[2] if len(pdf.pages) > 2 else pdf.pages[0]
    print(f"Width: {page.width}")
    print(f"Height: {page.height}")
    print("------ EXTRACTED TEXT ------")
    print(page.extract_text())
