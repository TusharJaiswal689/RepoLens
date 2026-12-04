from pathlib import Path
from pypdf import PdfWriter

test_dir = Path("misc/storage")
test_dir.mkdir(exist_ok=True)

# Corrupt PDF
(test_dir / "corrupt.pdf").write_bytes(
    b"%PDF-1.7\nInvalid PDF content"
)

# Empty TXT
(test_dir / "empty.txt").write_text("")

# Whitespace-only TXT
(test_dir / "whitespace.txt").write_text("   \n\n   ")

# Blank PDF
writer = PdfWriter()
writer.add_blank_page(width=612, height=792)
writer.write(test_dir / "blank.pdf")

# Password-protected PDF
writer = PdfWriter()
writer.add_blank_page(width=612, height=792)
writer.encrypt("test123")
writer.write(test_dir / "encrypted.pdf")