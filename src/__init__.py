"""
Explanation Evaluator Package
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .data_loader import DataLoader
from .model_interface import ModelInterface
from .evaluator import ExplanationEvaluator

__all__ = ['DataLoader', 'ModelInterface', 'ExplanationEvaluator']