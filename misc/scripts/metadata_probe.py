from app.services.file_handling.metadata import MetadataNormalizer


headings = [
    "**Salary Policy**",
    "  Salary Policy  ",
    "**Salary   Policy**",
    "__Employee Handbook__",
    "C++ Programming",
    "Salary & Benefits",
    "2 * 5 = 10",
]

for heading in headings:
    print(f"{heading!r} -> {MetadataNormalizer.normalize_heading(heading)!r}")

paths = [
    "/",
    "/**Employee Handbook** /",
    "/**Employee Handbook** /**Salary Policy** /",
    "/ Employee Handbook / Salary Policy /",
]

for path in paths:
    print(f"{path!r} -> {MetadataNormalizer.normalize_header_path(path)!r}")
