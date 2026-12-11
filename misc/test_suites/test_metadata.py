import pytest

from app.services.file_handling.metadata import MetadataNormalizer


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("**Salary Policy**", "Salary Policy"),
        ("  Salary Policy  ", "Salary Policy"),
        ("**Salary   Policy**", "Salary Policy"),
        ("__Employee Handbook__", "Employee Handbook"),
        ("C++ Programming", "C++ Programming"),
        ("Salary & Benefits", "Salary & Benefits"),
        ("2 * 5 = 10", "2 * 5 = 10"),
    ],
)
def test_normalize_heading(value, expected):
    assert MetadataNormalizer.normalize_heading(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/", "/"),
        ("/**Employee Handbook** /", "/Employee Handbook/"),
        (
            "/**Employee Handbook** /**Salary Policy** /",
            "/Employee Handbook/Salary Policy/",
        ),
        ("/ Employee Handbook / Salary Policy /", "/Employee Handbook/Salary Policy/"),
    ],
)
def test_normalize_header_path(value, expected):
    assert MetadataNormalizer.normalize_header_path(value) == expected
