from pathlib import Path

from pypdf import PdfWriter


test_dir = Path("misc/storage")
test_dir.mkdir(parents=True, exist_ok=True)

(test_dir / "corrupt.pdf").write_bytes(b"%PDF-1.7\nInvalid PDF content")
(test_dir / "empty.txt").write_text("", encoding="utf-8")
(test_dir / "whitespace.txt").write_text("   \n\n   ", encoding="utf-8")

blank_writer = PdfWriter()
blank_writer.add_blank_page(width=612, height=792)
blank_writer.write(test_dir / "blank.pdf")

encrypted_writer = PdfWriter()
encrypted_writer.add_blank_page(width=612, height=792)
encrypted_writer.encrypt("test123")
encrypted_writer.write(test_dir / "encrypted.pdf")

print(f"Created parser fixtures in {test_dir}")
