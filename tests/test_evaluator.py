"""
Tests for the explanation evaluator.
"""
import unittest
import sys
import os
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data_loader import DataLoader
from src.metrics.fidelity_metrics import FidelityMetrics
from src.metrics.simulatability_metrics import SimulatabilityMetrics
from src.metrics.consistency_metrics import ConsistencyMetrics
from src.utils import normalize_answer, clean_text

class TestDataLoader(unittest.TestCase):
    """Test DataLoader class."""
    
    def setUp(self):
        self.data_loader = DataLoader()
    
    def test_get_sample_data(self):
        """Test sample data generation."""
        sample_df = self.data_loader.get_sample_data()
        
        # Check required columns
        required_columns = ['question', 'complexity_level', 'math_type', 'short_answer', 'ground_truth_reasoning']
        for col in required_columns:
            self.assertIn(col, sample_df.columns)
        
        # Check data types
        self.assertTrue(len(sample_df) > 0)
        self.assertIsInstance(sample_df['question'].iloc[0], str)
    
    def test_clean_data(self):
        """Test data cleaning."""
        # Create test data with issues
        test_data = pd.DataFrame({
            'question': ['What is 2+2?', '  ', None],
            'complexity_level': ['easy', 'medium', 'hard'],
            'math_type': ['arithmetic', 'algebra', 'geometry'],
            'short_answer': ['4', '  x  ', None],
            'ground_truth_reasoning': ['Add 2 and 2', 'Complex reasoning', None]
        })
        
        cleaned_df = self.data_loader._clean_data(test_data)
        
        # Should remove rows with missing critical data
        self.assertEqual(len(cleaned_df), 1)  # Only first row should remain
        self.assertEqual(cleaned_df['short_answer'].iloc[0], '4')

class TestFidelityMetrics(unittest.TestCase):
    """Test FidelityMetrics class."""
    
    def setUp(self):
        self.fidelity_metrics = FidelityMetrics()
    
    def test_jaccard_similarity(self):
        """Test Jaccard similarity computation."""
        text1 = "This is a test sentence"
        text2 = "This is another test sentence"
        
        similarity = self.fidelity_metrics.jaccard_similarity(text1, text2)
        
        self.assertIsInstance(similarity, float)
        self.assertGreaterEqual(similarity, 0.0)
        self.assertLessEqual(similarity, 1.0)
    
    def test_perturb_explanation(self):
        """Test explanation perturbation."""
        original = "Step 1: Add numbers. Step 2: Get result."
        perturbed = self.fidelity_metrics.perturb_explanation(original, "shuffle")
        
        # Should be different from original (with high probability)
        # But have same words (just rearranged)
        original_words = set(original.split())
        perturbed_words = set(perturbed.split())
        
        self.assertEqual(original_words, perturbed_words)

class TestSimulatabilityMetrics(unittest.TestCase):
    """Test SimulatabilityMetrics class."""
    
    def setUp(self):
        self.sim_metrics = SimulatabilityMetrics()
    
    def test_compute_simulatability(self):
        """Test simulatability computation."""
        # Test exact match
        result = self.sim_metrics.compute_simulatability("5", "5")
        self.assertEqual(result, 1)
        
        # Test no match
        result = self.sim_metrics.compute_simulatability("5", "6")
        self.assertEqual(result, 0)
        
        # Test with formatting differences
        result = self.sim_metrics.compute_simulatability("5.", "5")
        self.assertEqual(result, 1)
    
    def test_clean_answer(self):
        """Test answer cleaning."""
        cleaned = self.sim_metrics._clean_answer("The answer is 5.")
        self.assertEqual(cleaned, "answer 5")
        
        cleaned = self.sim_metrics._clean_answer("5")
        self.assertEqual(cleaned, "5")
    
    def test_extract_number(self):
        """Test number extraction."""
        num = self.sim_metrics._extract_number("The answer is 42")
        self.assertEqual(num, 42.0)
        
        num = self.sim_metrics._extract_number("3.14159")
        self.assertAlmostEqual(num, 3.14159)
        
        num = self.sim_metrics._extract_number("1/2")
        self.assertEqual(num, 0.5)
        
        num = self.sim_metrics._extract_number("no numbers here")
        self.assertIsNone(num)

class TestConsistencyMetrics(unittest.TestCase):
    """Test ConsistencyMetrics class."""
    
    def setUp(self):
        self.consistency_metrics = ConsistencyMetrics()
    
    def test_explanation_similarity(self):
        """Test explanation similarity."""
        text1 = "First, we add the numbers"
        text2 = "First, we add the values"
        
        similarity = self.consistency_metrics.explanation_similarity(text1, text2)
        
        self.assertIsInstance(similarity, float)
        self.assertGreaterEqual(similarity, 0.0)
        self.assertLessEqual(similarity, 1.0)
        self.assertGreater(similarity, 0.7)  # Should be quite similar

class TestUtils(unittest.TestCase):
    """Test utility functions."""
    
    def test_normalize_answer(self):
        """Test answer normalization."""
        self.assertEqual(normalize_answer("5."), "5")
        self.assertEqual(normalize_answer("  The answer is 5!  "), "the answer is 5")
        self.assertEqual(normalize_answer("sqrt(25)"), "√(25)")
    
    def test_clean_text(self):
        """Test text cleaning."""
        dirty_text = "  This   has   extra   spaces  \n\t"
        cleaned = clean_text(dirty_text)
        self.assertEqual(cleaned, "This has extra spaces")

if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestDataLoader,
        TestFidelityMetrics,
        TestSimulatabilityMetrics,
        TestConsistencyMetrics,
        TestUtils
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)