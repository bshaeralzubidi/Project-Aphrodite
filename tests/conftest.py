import json
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def golden_vectors() -> dict:
    with open(DATA_DIR / "golden_vectors.json") as f:
        return json.load(f)
