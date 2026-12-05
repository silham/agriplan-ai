"""Quality gate, the look-ahead-free evaluation split and the registry bookkeeping."""
import pandas as pd

from agriplan import registry as G
from agriplan.validate import failed

HORIZONS = [14, 90, 180]


def frame():
    dates = pd.date_range("2025-01-01", "2026-12-01", freq="D")
    f = pd.concat([pd.DataFrame({"date": dates, "h": h}) for h in HORIZONS], ignore_index=True)
    f["target_date"] = f.date + pd.to_timedelta(f.h, unit="D")
    return f[f.target_date <= dates.max()]


def test_split_has_no_lookahead_and_scores_every_horizon_equally():
    last = pd.Timestamp("2026-12-01")
    train, score, cut = G.evaluation_split(frame(), last, HORIZONS)
    assert train.target_date.max() < cut <= score.date.min()      # nothing learned from after a scored forecast was made
    assert score.target_date.min() >= last - pd.Timedelta(days=G.EVAL_DAYS)
    counts = score.h.value_counts()
    assert set(counts.index) == set(HORIZONS) and counts.nunique() == 1


def test_gate_thresholds():
    assert not failed(G.evaluation_gate(0.08, 0.79, 5000))
    assert failed(G.evaluation_gate(0.04, 0.79, 5000))
    assert failed(G.evaluation_gate(0.08, 0.60, 5000))
    assert failed(G.evaluation_gate(0.08, 0.97, 5000))
    assert failed(G.evaluation_gate(0.08, 0.79, 10))


def test_rejected_model_does_not_replace_production():
    reg = {"production": None, "versions": []}
    G.add(reg, {"version": "v1", "status": "production"})
    G.add(reg, {"version": G.next_version(reg), "status": "rejected"})
    assert reg["production"] == "v1" and G.production(reg)["version"] == "v1"
    G.add(reg, {"version": G.next_version(reg), "status": "production"})
    assert reg["production"] == "v3"
    assert [v["status"] for v in reg["versions"]] == ["superseded", "rejected", "production"]


def test_data_hash_ignores_row_order_but_sees_changes():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "key": ["a", "a"], "price_avg": [1.0, 2.0]})
    assert G.data_hash(df) == G.data_hash(df.iloc[::-1])
    assert G.data_hash(df) != G.data_hash(df.assign(price_avg=[1.0, 3.0]))
