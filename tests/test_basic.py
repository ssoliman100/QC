"""
Basic tests for the explanation evaluator.
"""
import unittest
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data_loader import DataLoader
from src.metrics.fidelity_metrics import FidelityMetrics

class TestBasicFunctionality(unittest.TestCase):
    """Test basic functionality."""
    
    def test_data_loader(self):
        """Test data loader."""
        loader = DataLoader()
        sample_data = loader.get_sample_data()
        self.assertTrue(len(sample_data) > 0)
    
    def test_fidelity_metrics(self):
        """Test fidelity metrics."""
        metrics = FidelityMetrics()
        similarity = metrics.jaccard_similarity("test", "test")
        self.assertEqual(similarity, 1.0)

if __name__ == '__main__':
    unittest.main()