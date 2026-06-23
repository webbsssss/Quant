import os

import numpy as np
import pandas as pd

from src.cross_sectional import CrossSectionalConfig
from src.live_tracker import (
    append_signals_log,
    compute_live_record,
    get_inception,
    merge_price_update,
)


def test_merge_price_update_dedupes_and_sorts():
    idx1 = pd.bdate_range("2026-01-01", periods=5)
    a = pd.DataFrame({"Close": [1, 2, 3, 4, 5]}, index=idx1)
    idx2 = pd.bdate_range("2026-01-05", periods=5)  # overlaps last row of a
    b = pd.DataFrame({"Close": [99, 6, 7, 8, 9]}, index=idx2)
    m = merge_price_update(a, b)
    assert m.index.is_monotonic_increasing
    assert not m.index.has_duplicates
    # Overlapping dates take the fresh values; union of the two ranges.
    assert m.loc[idx2[0], "Close"] == 99
    assert len(m) == len(idx1.union(idx2))


def test_merge_handles_tz_aware_existing():
    # Cached CSVs may be tz-aware (+05:30); fresh data is tz-naive.
    aware = pd.DataFrame({"Close": [1.0, 2.0]},
                         index=pd.bdate_range("2026-01-01", periods=2, tz="Asia/Kolkata"))
    naive = pd.DataFrame({"Close": [3.0]}, index=pd.bdate_range("2026-01-05", periods=1))
    m = merge_price_update(aware, naive)
    assert m.index.tz is None          # normalised to tz-naive
    assert len(m) == 3


def test_inception_is_immutable(tmp_path):
    d = str(tmp_path)
    first = get_inception(d, pd.Timestamp("2026-06-21"))
    again = get_inception(d, pd.Timestamp("2030-01-01"))  # default ignored once set
    assert first == pd.Timestamp("2026-06-21")
    assert again == first


def test_append_signals_log(tmp_path):
    d = str(tmp_path)
    w = pd.Series({"A": 0.5, "B": 0.5, "C": 0.0})
    append_signals_log(d, pd.Timestamp("2026-06-21T10:00"), pd.Timestamp("2026-06-21"), w)
    append_signals_log(d, pd.Timestamp("2026-07-21T10:00"), pd.Timestamp("2026-07-21"),
                       pd.Series({"A": 1.0}))
    df = pd.read_csv(os.path.join(d, "signals_log.csv"))
    # Zero-weight C dropped; two runs appended.
    assert set(df["symbol"]) == {"A", "B"}
    assert df["run_timestamp"].nunique() == 2
    assert len(df) == 3


def _synthetic_price_dict(n=520, seed=2):
    idx = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.default_rng(seed)
    price = {}
    for i, drift in enumerate(np.linspace(-0.0004, 0.0010, 16)):
        c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.004, n)))
        price[f"S{i}"] = pd.DataFrame(
            {"Open": c, "High": c * 1.005, "Low": c * 0.995, "Close": c,
             "Volume": np.full(n, 1e6)}, index=idx)
    return price, idx


def test_compute_live_record_deterministic():
    price, idx = _synthetic_price_dict()
    inception = idx[300]
    asof = idx[-1]
    cfg = CrossSectionalConfig(top_quantile=0.25, max_weight=0.5,
                               target_vol=None, use_residual_momentum=False)
    res, weights, last_date = compute_live_record(price, inception, asof, cfg)

    assert res.equity.notna().all() and (res.equity > 0).all()
    assert len(res.equity) > 1
    assert last_date == pd.Timestamp(asof)
    # Long-only, uncapped here -> fully invested target.
    assert abs(weights.sum() - 1.0) < 1e-6
    # Re-running yields an identical curve (point-in-time determinism).
    res2, _, _ = compute_live_record(price, inception, asof, cfg)
    pd.testing.assert_series_equal(res.equity, res2.equity)
