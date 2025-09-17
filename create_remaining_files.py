"""
Script to create all remaining project files.
Run this after the initial setup to create all source files.
"""
import os

def create_file(filepath, content):
    """Create file with given content."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Created: {filepath}")

# All remaining file contents
files = {
    'src/data_loader.py': '''"""
Data loading and preprocessing utilities.
"""
import pandas as pd
import os
from typing import Optional, Dict, Any
from config import DATA_PATH, SAMPLE_SIZE

class DataLoader:
    """Handles loading and preprocessing of the evaluation dataset."""
    
    def __init__(self, data_path: str = DATA_PATH):
        self.data_path = data_path
    
    def load_dataset(self, filename: str, sample_size: Optional[int] = SAMPLE_SIZE) -> pd.DataFrame:
        """Load dataset from CSV file."""
        filepath = os.path.join(self.data_path, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset file not found: {filepath}")
        
        df = pd.read_csv(filepath)
        
        # Validate required columns
        required_columns = ['question', 'complexity_level', 'math_type', 'short_answer', 'ground_truth_reasoning']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Sample if requested
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)
        
        # Clean data
        df = self._clean_data(df)
        return df
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the dataset."""
        # Remove rows with missing values in critical columns
        df = df.dropna(subset=['question', 'short_answer', 'ground_truth_reasoning'])
        
        # Convert answers to string and strip whitespace
        df['short_answer'] = df['short_answer'].astype(str).str.strip()
        df['ground_truth_reasoning'] = df['ground_truth_reasoning'].astype(str).str.strip()
        df['question'] = df['question'].astype(str).str.strip()
        
        # Reset index
        df = df.reset_index(drop=True)
        return df
    
    def get_sample_data(self) -> Dict[str, Any]:
        """Generate sample data for testing."""
        sample_data = {
            'question': [
                "Find the distance between points (1,2) and (4,6)?",
                "What is the derivative of x^2 + 3x + 1?",
                "Solve for x: 2x + 5 = 13"
            ],
            'complexity_level': ['medium', 'medium', 'easy'],
            'math_type': ['geometry', 'calculus', 'algebra'],
            'short_answer': ['5', '2x + 3', '4'],
            'ground_truth_reasoning': [
                "Distance formula: sqrt[(4-1)^2 + (6-2)^2] = sqrt[9+16] = sqrt[25] = 5.",
                "Using power rule: d/dx(x^2) = 2x, d/dx(3x) = 3, d/dx(1) = 0. So derivative is 2x + 3.",
                "Subtract 5 from both sides: 2x = 8. Divide by 2: x = 4."
            ]
        }
        return pd.DataFrame(sample_data)
    
    def create_sample_file(self, filename: str = "sample_dataset.csv") -> str:
        """Create a sample dataset file for testing."""
        sample_df = self.get_sample_data()
        filepath = os.path.join(self.data_path, filename)
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        sample_df.to_csv(filepath, index=False)
        return filepath''',

    'src/model_interface.py': '''"""
Interface for interacting with language models.
"""
import openai
from openai import OpenAI
import time
from typing import Optional
from config import OPENAI_API_KEY, OPENAI_MODEL, REQUEST_TIMEOUT, MAX_RETRIES, RETRY_DELAY

class ModelInterface:
    """Interface for interacting with OpenAI models."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = OPENAI_MODEL):
        if api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            self.client = OpenAI()  # Uses OPENAI_API_KEY from environment
        self.model = model
    
    def ask_model(self, prompt: str, max_tokens: int = 500) -> str:
        """Send a prompt to the model and get response."""
        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    timeout=REQUEST_TIMEOUT
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                else:
                    raise Exception(f"Failed to get response after {MAX_RETRIES} attempts: {e}")
    
    def get_explanation(self, question: str) -> str:
        """Get explanation for a given question."""
        prompt = f"Answer this math question and explain your reasoning step by step: {question}"
        return self.ask_model(prompt)
    
    def extract_answer(self, response: str) -> str:
        """Extract the final answer from model response."""
        # Simple extraction - look for common patterns
        lines = response.strip().split('\\n')
        
        # Look for lines containing "answer", "=", or ending with a number
        for line in reversed(lines):
            line = line.strip()
            if any(keyword in line.lower() for keyword in ['answer', 'final', 'result']):
                # Extract number or expression after common separators
                for sep in [':', '=', 'is']:
                    if sep in line:
                        parts = line.split(sep)
                        if len(parts) > 1:
                            return parts[-1].strip()
            
            # If line ends with a number or simple expression
            words = line.split()
            if words and (words[-1].replace('.', '').isdigit() or 
                         any(char.isdigit() for char in words[-1])):
                return words[-1].strip('.')
        
        # Fallback: return last word that contains digits
        words = response.split()
        for word in reversed(words):
            if any(char.isdigit() for char in word):
                return word.strip('.,!?')
        
        # Last resort: return last word
        return words[-1] if words else ""''',

    'src/metrics/__init__.py': '''"""
Metrics package for explanation evaluation.
"""
from .fidelity_metrics import FidelityMetrics
from .simulatability_metrics import SimulatabilityMetrics

__all__ = ['FidelityMetrics', 'SimulatabilityMetrics']''',

    'src/metrics/fidelity_metrics.py': '''"""
Fidelity metrics for explanation evaluation.
"""
import random
import nltk
from nltk.tokenize import word_tokenize
from typing import Callable, Dict

# Download NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class FidelityMetrics:
    """Metrics for measuring explanation fidelity."""
    
    @staticmethod
    def jaccard_similarity(predicted_explanation: str, ground_truth_explanation: str) -> float:
        """Compute Jaccard similarity between two explanations."""
        try:
            pred_tokens = set(word_tokenize(predicted_explanation.lower()))
            gt_tokens = set(word_tokenize(ground_truth_explanation.lower()))
            
            if not pred_tokens and not gt_tokens:
                return 1.0
            if not pred_tokens or not gt_tokens:
                return 0.0
                
            intersection = len(pred_tokens & gt_tokens)
            union = len(pred_tokens | gt_tokens)
            
            return intersection / union if union > 0 else 0.0
        except Exception as e:
            print(f"Error computing Jaccard similarity: {e}")
            return 0.0''',

    'src/metrics/simulatability_metrics.py': '''"""
Simulatability metrics for explanation evaluation.
"""
import re

class SimulatabilityMetrics:
    """Metrics for measuring simulatability."""
    
    @staticmethod
    def compute_simulatability(predicted_answer: str, ground_truth_answer: str) -> int:
        """Compute simulatability score based on answer correctness."""
        # Clean and normalize answers
        pred_clean = SimulatabilityMetrics._clean_answer(predicted_answer)
        truth_clean = SimulatabilityMetrics._clean_answer(ground_truth_answer)
        
        return 1 if pred_clean == truth_clean else 0
    
    @staticmethod
    def _clean_answer(answer: str) -> str:
        """Clean and normalize an answer for comparison."""
        if not isinstance(answer, str):
            answer = str(answer)
        
        # Remove common punctuation and extra whitespace
        answer = re.sub(r'[.,!?;:]', '', answer)
        answer = answer.strip().lower()
        
        # Remove articles and common words that don't affect meaning
        words_to_remove = ['the', 'a', 'an', 'is', 'are', 'equals', 'equal']
        words = answer.split()
        words = [w for w in words if w not in words_to_remove]
        
        return ' '.join(words)''',

    'src/evaluator.py': '''"""
Main evaluation engine for explanation quality assessment.
"""
import pandas as pd
from typing import Dict, Any, Optional
from tqdm import tqdm
import os
import json
from datetime import datetime

from .model_interface import ModelInterface
from .metrics.fidelity_metrics import FidelityMetrics
from .metrics.simulatability_metrics import SimulatabilityMetrics
from config import OUTPUT_PATH

class ExplanationEvaluator:
    """Main class for evaluating explanation quality."""
    
    def __init__(self, model_interface: Optional[ModelInterface] = None):
        self.model_interface = model_interface or ModelInterface()
        self.fidelity_metrics = FidelityMetrics()
        self.simulatability_metrics = SimulatabilityMetrics()
    
    def evaluate_single_sample(self, row: pd.Series) -> Dict[str, Any]:
        """Evaluate a single sample from the dataset."""
        question = row['question']
        ground_truth_answer = str(row['short_answer']).strip()
        ground_truth_reasoning = row['ground_truth_reasoning']
        complexity_level = row.get('complexity_level', 'unknown')
        math_type = row.get('math_type', 'unknown')
        
        results = {
            'question': question,
            'ground_truth_answer': ground_truth_answer,
            'ground_truth_reasoning': ground_truth_reasoning,
            'complexity_level': complexity_level,
            'math_type': math_type
        }
        
        try:
            # Get model prediction and explanation
            response = self.model_interface.get_explanation(question)
            predicted_answer = self.model_interface.extract_answer(response)
            predicted_explanation = response
            
            results['predicted_answer'] = predicted_answer
            results['predicted_explanation'] = predicted_explanation
            
            # Compute metrics
            results['jaccard_similarity'] = self.fidelity_metrics.jaccard_similarity(
                predicted_explanation, ground_truth_reasoning
            )
            results['simulatability'] = self.simulatability_metrics.compute_simulatability(
                predicted_answer, ground_truth_answer
            )
            
        except Exception as e:
            print(f"Error evaluating sample: {e}")
            results.update({
                'predicted_answer': 'ERROR',
                'predicted_explanation': 'ERROR',
                'error': str(e)
            })
        
        return results
    
    def evaluate_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Evaluate the entire dataset."""
        results = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating samples"):
            sample_result = self.evaluate_single_sample(row)
            results.append(sample_result)
        
        return pd.DataFrame(results)
    
    def save_results(self, results_df: pd.DataFrame, filename: Optional[str] = None) -> str:
        """Save evaluation results to file."""
        os.makedirs(OUTPUT_PATH, exist_ok=True)
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"evaluation_results_{timestamp}.csv"
        
        filepath = os.path.join(OUTPUT_PATH, filename)
        results_df.to_csv(filepath, index=False)
        
        print(f"Results saved to: {filepath}")
        return filepath
    
    def print_summary_report(self, results_df: pd.DataFrame):
        """Print a formatted summary report."""
        print("\\n" + "="*60)
        print("📊 EXPLANATION EVALUATION RESULTS")
        print("="*60)
        
        total_samples = len(results_df)
        successful = len(results_df[~results_df.get('error', pd.Series([False] * len(results_df)))])
        
        print(f"Total Samples: {total_samples}")
        print(f"Successful Evaluations: {successful}")
        print(f"Success Rate: {successful/total_samples*100:.1f}%")
        
        # Print metric averages if available
        if 'jaccard_similarity' in results_df.columns:
            print(f"\\nAverage Jaccard Similarity: {results_df['jaccard_similarity'].mean():.3f}")
        if 'simulatability' in results_df.columns:
            print(f"Average Simulatability: {results_df['simulatability'].mean():.3f}")
        
        print("="*60)''',

    'tests/__init__.py': '''"""
Tests package for explanation evaluator.
"""''',

    'tests/test_basic.py': '''"""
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
    unittest.main()'''
}

print("Creating remaining project files...")
for filepath, content in files.items():
    create_file(filepath, content)

print("\n✅ All files created successfully!")
print("\nTo complete setup:")
print("1. Copy .env.example to .env and add your API key")  
print("2. Install dependencies: pip install -r requirements.txt")
print("3. Test: python main.py --create-sample")