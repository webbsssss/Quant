"""
Tests for src/fundamentals.py - Fundamental Data Integration.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.fundamentals import (
    FundamentalSnapshot,
    FundamentalDataFetcher,
    FundamentalFeatureEngineer,
    fetch_fundamental_features,
)


class TestFundamentalSnapshot(unittest.TestCase):

    def test_to_dict(self):
        snap = FundamentalSnapshot(
            symbol="RELIANCE",
            date="2026-05-26",
            pe_trailing=25.5,
            roe=0.18,
            debt_to_equity=0.45,
        )
        d = snap.to_dict()
        self.assertEqual(d["pe_trailing"], 25.5)
        self.assertEqual(d["roe"], 0.18)
        self.assertEqual(d["debt_to_equity"], 0.45)
        self.assertIsNone(d["pb_ratio"])


class TestFundamentalFeatureEngineer(unittest.TestCase):

    def setUp(self):
        self.engineer = FundamentalFeatureEngineer()
    
    def test_compute_features_basic(self):
        snap = FundamentalSnapshot(
            symbol="TEST",
            date="2026-05-26",
            pe_trailing=20.0,
            roe=0.20,
            gross_margin=0.40,
            revenue_growth=0.15,
            debt_to_equity=0.30,
            fcf_yield=0.05,
        )
        features = self.engineer.compute_features(snap)
        
        self.assertIn("fund_pe_trailing", features)
        self.assertIn("fund_roe", features)
        self.assertIn("fund_quality_score", features)
        self.assertIn("fund_value_score", features)
        self.assertIn("fund_growth_score", features)
        self.assertIn("fund_health_score", features)
        self.assertIn("fund_qvgm_score", features)
    
    def test_quality_score_high_roe(self):
        """High ROE should give high quality score."""
        snap = FundamentalSnapshot(
            symbol="TEST",
            date="2026-05-26",
            roe=0.30,
            gross_margin=0.50,
        )
        features = self.engineer.compute_features(snap)
        
        self.assertGreater(features["fund_quality_score"], 1.0)
    
    def test_value_score_low_pe(self):
        """Low P/E should give high value score."""
        snap = FundamentalSnapshot(
            symbol="TEST",
            date="2026-05-26",
            pe_trailing=10.0,
            pb_ratio=1.5,
        )
        features = self.engineer.compute_features(snap)
        
        self.assertGreater(features["fund_value_score"], 0.5)
    
    def test_growth_score_with_revenue(self):
        """Revenue growth should boost growth score."""
        snap = FundamentalSnapshot(
            symbol="TEST",
            date="2026-05-26",
            revenue_growth=0.25,
            earnings_growth=0.20,
        )
        features = self.engineer.compute_features(snap)
        
        self.assertGreater(features["fund_growth_score"], 1.0)
    
    def test_health_score_low_debt(self):
        """Low debt should give high health score."""
        snap = FundamentalSnapshot(
            symbol="TEST",
            date="2026-05-26",
            debt_to_equity=0.10,
            current_ratio=2.5,
        )
        features = self.engineer.compute_features(snap)
        
        self.assertGreater(features["fund_health_score"], 0.5)
    
    def test_qvgm_composite(self):
        """QVGM should be weighted average."""
        snap = FundamentalSnapshot(
            symbol="TEST",
            date="2026-05-26",
            roe=0.20,
            gross_margin=0.40,
            pe_trailing=15.0,
            fcf_yield=0.06,
            revenue_growth=0.20,
            debt_to_equity=0.20,
            current_ratio=2.0,
        )
        features = self.engineer.compute_features(snap)
        
        qvgm = features["fund_qvgm_score"]
        self.assertGreater(qvgm, 0)
        self.assertLess(qvgm, 3)
    
    def test_zscore_with_cross_sectional(self):
        """Z-scores computed when cross-sectional stats provided."""
        snap = FundamentalSnapshot(
            symbol="TEST",
            date="2026-05-26",
            pe_trailing=20.0,
        )
        stats = {"pe_trailing": (25.0, 5.0)}  # mean=25, std=5
        features = self.engineer.compute_features(snap, stats)
        
        expected_z = (20.0 - 25.0) / 5.0
        self.assertAlmostEqual(features["fund_pe_trailing_zscore"], expected_z)
    
    def test_empty_snapshot_composites_zero(self):
        """Empty snapshot returns composite scores all zero."""
        snap = FundamentalSnapshot(symbol="TEST", date="2026-05-26")
        features = self.engineer.compute_features(snap)
        
        self.assertEqual(features["fund_quality_score"], 0)
        self.assertEqual(features["fund_value_score"], 0)
        self.assertEqual(features["fund_growth_score"], 0)
        self.assertEqual(features["fund_health_score"], 0)
        self.assertEqual(features["fund_qvgm_score"], 0)


class TestFetchFundamentalFeatures(unittest.TestCase):

    def test_returns_dict(self):
        """One-shot function returns dict."""
        features = fetch_fundamental_features("FAKE_SYMBOL")
        self.assertIsInstance(features, dict)


if __name__ == "__main__":
    unittest.main()
