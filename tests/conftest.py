from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture(scope="session")
def fixtures() -> Path:
    return ROOT / "tests/fixtures"


@pytest.fixture
def binary(fixtures: Path) -> bytes:
    return (fixtures / "chunks/x86_64-5.5-debug.luac").read_bytes()
