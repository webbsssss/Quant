import numpy as np
import pandas as pd

from src.news_sentiment import (
    lexicon_score,
    score_headlines,
    append_sentiment,
    load_sentiment_series,
    sentiment_scores_asof,
)
from src.cross_sectional import (
    CrossSectionalConfig,
    composite_score,
    build_close_panel,
)


def test_lexicon_polarity_and_negation():
    assert lexicon_score("Company profit surges to record high") > 0
    assert lexicon_score("Fraud probe triggers loss and downgrade") < 0
    assert lexicon_score("") == 0.0
    # Negation flips an adjacent positive term.
    assert lexicon_score("analysts not bullish") < 0


def test_score_headlines_average():
    assert score_headlines([]) == 0.0
    s = score_headlines(["record profit surge", "fraud probe loss"])
    assert -1.0 <= s <= 1.0


def test_pit_store_append_and_dedupe(tmp_path):
    d = str(tmp_path)
    append_sentiment(d, "ABC", 0.4, 5, capture_date=pd.Timestamp("2026-01-05"))
    append_sentiment(d, "ABC", -0.2, 3, capture_date=pd.Timestamp("2026-01-06"))
    # Same-day re-capture overwrites, not duplicates.
    append_sentiment(d, "ABC", 0.9, 8, capture_date=pd.Timestamp("2026-01-06"))

    s = load_sentiment_series(d, "ABC")
    assert len(s) == 2
    assert list(s.index) == [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")]
    assert abs(s.iloc[-1] - 0.9) < 1e-9


def test_sentiment_asof_is_point_in_time(tmp_path):
    d = str(tmp_path)
    append_sentiment(d, "ABC", 0.5, 4, capture_date=pd.Timestamp("2026-01-10"))
    append_sentiment(d, "ABC", 0.8, 6, capture_date=pd.Timestamp("2026-02-20"))  # future

    # As of 2026-01-15 with 1-day lag: only the Jan-10 score is visible.
    sc = sentiment_scores_asof(d, ["ABC", "XYZ"], pd.Timestamp("2026-01-15"),
                               lag_days=1, max_age_days=21)
    assert abs(sc["ABC"] - 0.5) < 1e-9      # future Feb score not used
    assert np.isnan(sc["XYZ"])              # no data -> NaN (neutral)

    # The Jan-10 score is stale (>21d) by mid-Feb, before the Feb score clears lag.
    stale = sentiment_scores_asof(d, ["ABC"], pd.Timestamp("2026-02-05"),
                                  lag_days=1, max_age_days=21)
    assert np.isnan(stale["ABC"])


def _panel(n=320, seed=5):
    idx = pd.bdate_range("2021-01-01", periods=n)
    rng = np.random.default_rng(seed)
    price = {}
    for i, drift in enumerate(np.linspace(-0.0004, 0.0008, 12)):
        c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.004, n)))
        price[f"S{i}"] = pd.DataFrame({"Close": c}, index=idx)
    return build_close_panel(price)


def test_soft_overlay_is_neutral_when_absent():
    close = _panel()
    t = close.index[-1]
    base = composite_score(close, t, CrossSectionalConfig(w_lowvol=1.0))
    # Enabling the sentiment weight but providing no scores must not change anything.
    same = composite_score(close, t, CrossSectionalConfig(w_lowvol=1.0, w_sentiment=0.5),
                           sentiment_scores=None)
    pd.testing.assert_series_equal(base.sort_index(), same.sort_index())


def test_soft_overlay_tilts_when_present():
    close = _panel()
    t = close.index[-1]
    cfg = CrossSectionalConfig(w_lowvol=1.0, w_sentiment=1.0)
    base = composite_score(close, t, CrossSectionalConfig(w_lowvol=1.0))
    # Strong positive sentiment on S0, strong negative on S1, others missing.
    sent = pd.Series({"S0": 0.9, "S1": -0.9})
    tilted = composite_score(close, t, cfg, sentiment_scores=sent)
    # S0 should rise and S1 should fall relative to baseline; untouched names equal.
    assert tilted["S0"] > base["S0"]
    assert tilted["S1"] < base["S1"]
