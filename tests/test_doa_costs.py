"""DOA parser regression test against values read by hand from the source PDF.

Source table: DOA Cost of Cultivation 2025 Yala, Table 2.16 (Cabbage, irrigated, Nuwara-Eliya):
total incl. imputed Rs 594,143/ac, excl. imputed Rs 483,551/ac, yield 10,175 kg/ac, price Rs 87/kg.
"""
from pathlib import Path

import pytest

from agriplan import doa_costs

PDF = next(iter(sorted((Path(__file__).resolve().parents[1] / "data/raw/doa").glob("*.pdf"))), None)


def test_harti_item_mapping():
    assert doa_costs.harti_item("Pole bean") == "Beans"
    assert doa_costs.harti_item("Beet - root") == "Beet root"
    assert doa_costs.harti_item("Unknown crop") is None


@pytest.mark.skipif(PDF is None, reason="raw DOA PDFs not downloaded (run scripts/build_costs.py)")
def test_cabbage_2025_yala_values():
    frames = [doa_costs.parse_pdf(p, "Cost of Cultivation 2025 Yala") for p in PDF.parent.glob("*.pdf")]
    import pandas as pd
    df = pd.concat(frames)
    row = df[(df.crop_raw.str.lower() == "cabbage") & (df.district.str.contains("Nuwara")) &
             (df.yield_kg_per_acre == 10175)]
    assert len(row) >= 1
    r = row.iloc[0]
    assert r.cost_incl_imputed_lkr_per_acre == 594143
    assert r.cost_excl_imputed_lkr_per_acre == 483551
    assert r.farmgate_price_lkr_per_kg == 87


def test_four_digit_numbers_without_a_comma_are_not_truncated():
    import re
    assert re.findall(doa_costs._NUM, "1181 * 2918 594,143 87 111.67") == ["1181", "2918", "594,143", "87", "111.67"]
