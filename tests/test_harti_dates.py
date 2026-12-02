import pandas as pd

from agriplan import harti

T = pd.Timestamp


def test_content_date_trusted_when_close():
    assert harti.resolve_date(T("2023-03-02"), T("2023-03-01")) == (T("2023-03-01"), "content")
    assert harti.resolve_date(T("2023-03-02"), T("2023-03-02")) == (T("2023-03-02"), "content")


def test_stale_header_falls_back_to_filename():
    assert harti.resolve_date(T("2023-02-02"), T("2022-11-04")) == (T("2023-02-02"), "file_stale_header")


def test_filename_year_typo_uses_content():
    assert harti.resolve_date(T("2022-01-01"), T("2022-12-31")) == (T("2022-12-31"), "content_year_fix")


def test_missing_content_date():
    assert harti.resolve_date(T("2023-02-02"), None) == (T("2023-02-02"), "file")


def test_canonicalisation_keeps_distinct_series():
    assert harti.canon_item("Brinjals (Village)") == "Brinjals (Village)"
    assert harti.canon_item("Brinjal") == "Brinjals"
    assert harti.canon_item("Ladies Finger") == "Ladies Fingers"
    assert harti.canon_item("Sweet Potato") == "Sweet Potatoe"


def test_market_prefix_match_handles_clipped_header():
    assert harti._match_market("Thambuththegam") == "Thambuththegama"
    assert harti._match_market("Cabbage (Kandy)") is None
