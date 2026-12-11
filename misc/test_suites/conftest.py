from pathlib import Path

import pytest


@pytest.fixture
def fixture_storage_dir():
    return Path(__file__).resolve().parents[1] / "misc" / "storage"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: requires PostgreSQL or another external service",
    )
