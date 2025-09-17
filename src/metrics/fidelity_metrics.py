"""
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
            return 0.0