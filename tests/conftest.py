import pytest

from rag_api.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "rag.db")
