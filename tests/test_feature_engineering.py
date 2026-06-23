import unittest
import pandas as pd
import numpy as np
from src.feature_engineering import FeatureEngineer

class TestFeatureEngineer(unittest.TestCase):
    def setUp(self):
        # Minimal sample data
        self.df = pd.DataFrame({
            'Open': [100, 102, 101, 103, 104, 105, 106, 107, 108, 109],
            'High': [101, 103, 102, 104, 105, 106, 107, 108, 109, 110],
            'Low': [99, 101, 100, 102, 103, 104, 105, 106, 107, 108],
            'Close': [100, 102, 101, 103, 104, 105, 106, 107, 108, 109],
            'Volume': [1000, 1100, 1050, 1200, 1300, 1250, 1400, 1350, 1500, 1550]
        }, index=pd.date_range('2023-01-01', periods=10))
        self.engineer = FeatureEngineer(data_dir="../data")

    def test_technical_indicators(self):
        result = self.engineer.calculate_technical_indicators(self.df)
        self.assertIsNotNone(result)
        self.assertIn('SMA_20', result.columns)
        self.assertIn('Supertrend', result.columns)

    def test_sentiment_features(self):
        result = self.engineer.add_sentiment_features(self.df, 'TEST')
        self.assertIn('news_sentiment', result.columns)

if __name__ == "__main__":
    unittest.main()
