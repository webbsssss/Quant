"""CLI pipeline stage: trading-system command implementations."""
import logging
import os

import pandas as pd

from cli import BASE_DIR
from src.news_sentiment import sentiment_scores_asof, update_sentiment_store

logger = logging.getLogger(__name__)

def run_update_sentiment(symbols, backend="lexicon"):
    """Fetch + score + append today's news sentiment for the universe, then
    print a point-in-time cross-sectional snapshot.
    """
    logger.info("=" * 60)
    logger.info("STEP: NEWS SENTIMENT UPDATE (point-in-time capture)")
    logger.info("=" * 60)

    from src import config as cfg_mod
    universe = symbols or getattr(cfg_mod, "STOCK_UNIVERSE_EXTENDED", cfg_mod.STOCK_UNIVERSE)
    data_dir = os.path.join(BASE_DIR, "data")

    captured = update_sentiment_store(universe, data_dir, backend=backend)
    if not captured:
        logger.warning("No sentiment captured.")
        return None

    today = pd.Timestamp.today().normalize()
    snap = sentiment_scores_asof(data_dir, universe, today + pd.Timedelta(days=1)).dropna()
    snap = snap.sort_values(ascending=False)
    logger.info(f"Captured sentiment for {len(captured)} symbols using '{backend}' backend.")
    if not snap.empty:
        logger.info("Top positive sentiment:")
        for s, v in snap.head(8).items():
            logger.info(f"  {s:<12} {v:+.3f}")
        logger.info("Top negative sentiment:")
        for s, v in snap.tail(5).items():
            logger.info(f"  {s:<12} {v:+.3f}")
    logger.info("Sentiment appended to data/sentiment/<symbol>.csv (append-only PIT store).")
    return captured


