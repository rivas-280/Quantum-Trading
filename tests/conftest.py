import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".claude" / "skills" / "etf-signal-scanner" / "scripts"))
import trade_journal  # noqa: E402


@pytest.fixture(autouse=True)
def _journal_in_tmp(tmp_path, monkeypatch):
    """No test writes the real state/trade_journal.json."""
    monkeypatch.setattr(trade_journal, "JOURNAL_FILE", tmp_path / "trade_journal.json")
