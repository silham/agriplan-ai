"""Streamlit AppTest smoke test (skipped when model artifacts are not present)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTS = [ROOT / "models/catboost_q.cbm", ROOT / "models/model_card.json", ROOT / "data/processed/prices.parquet"]


@pytest.mark.skipif(not all(p.exists() for p in ARTS), reason="model artifacts not built")
def test_app_renders_without_exception():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Farmer profile" in h.value for h in at.sidebar.header)
