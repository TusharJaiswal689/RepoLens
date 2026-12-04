import pdfplumber

from app.config import FILE_PATH

with pdfplumber.open(FILE_PATH) as pdf:
    print(f"Total Pages: {len(pdf.pages)}")

    page = pdf.pages[2]

    print(f"Width: {page.width}")
    print(f"Height: {page.height}")

    print(f"------ EXTRACTED TEXT ------\n")
    print(page.extract_text())