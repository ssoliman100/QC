"""
Utility functions for the explanation evaluator.
"""
import os
import json
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import nltk
from config import NLTK_DOWNLOADS

def setup_nltk():
    """Download required NLTK data."""
    for download in NLTK_DOWNLOADS:
        try:
            nltk.data.find(f'tokenizers/{download}')
        except LookupError:
            print(f"Downloading NLTK data: {download}")
            nltk.download(download, quiet=True)

def ensure_directory(path: str):
    """Ensure directory exists, create if it doesn't."""
    os.makedirs(path, exist_ok=True)

def save_json(data: Dict[str, Any], filepath: str):
    """Save dictionary to JSON file."""
    ensure_directory(os.path.dirname(filepath))
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def load_json(filepath: str) -> Dict[str, Any]:
    """Load dictionary from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def normalize_answer(answer: str) -> str:
    """
    Normalize answer for comparison.
    
    Args:
        answer: Raw answer string
        
    Returns:
        Normalized answer
    """
    if not isinstance(answer, str):
        answer = str(answer)
    
    # Remove extra whitespace and convert to lowercase
    answer = answer.strip().lower()
    
    # Remove common punctuation
    for punct in '.,!?;:':
        answer = answer.replace(punct, '')
    
    # Handle mathematical expressions
    answer = answer.replace('sqrt', '√')
    answer = answer.replace('pi', 'π')
    
    return answer

def extract_metrics_from_results(results_df: pd.DataFrame) -> Dict[str, List[float]]:
    """
    Extract metric columns from results DataFrame.
    
    Args:
        results_df: Results DataFrame
        
    Returns:
        Dictionary mapping metric names to lists of values
    """
    metric_columns = [
        'jaccard_similarity', 'causal_fidelity', 'efs_score',
        'prediction_drop', 'sufficiency_score', 'simulatability',
        'explanation_similarity', 'sensitivity_score',
        'rouge1', 'rouge2', 'rougeL', 'bleu', 'bertscore_f1',
        'counterfactual_score', 'paraphrase_consistency'
    ]
    
    metrics = {}
    for col in metric_columns:
        if col in results_df.columns:
            # Remove NaN values and convert to list
            values = results_df[col].dropna().tolist()
            if values:  # Only add if we have values
                metrics[col] = values
    
    return metrics

def compute_metric_statistics(values: List[float]) -> Dict[str, float]:
    """
    Compute statistics for a list of metric values.
    
    Args:
        values: List of metric values
        
    Returns:
        Dictionary with statistics
    """
    if not values:
        return {}
    
    values_array = np.array(values)
    return {
        'mean': float(np.mean(values_array)),
        'std': float(np.std(values_array)),
        'min': float(np.min(values_array)),
        'max': float(np.max(values_array)),
        'median': float(np.median(values_array)),
        'q25': float(np.percentile(values_array, 25)),
        'q75': float(np.percentile(values_array, 75)),
        'count': len(values)
    }

def format_metric_name(metric_name: str) -> str:
    """
    Format metric name for display.
    
    Args:
        metric_name: Raw metric name
        
    Returns:
        Formatted metric name
    """
    # Replace underscores with spaces and title case
    formatted = metric_name.replace('_', ' ').title()
    
    # Special cases
    replacements = {
        'Efs': 'EFS',
        'Bertscore': 'BERTScore',
        'Rouge': 'ROUGE',
        'Bleu': 'BLEU'
    }
    
    for old, new in replacements.items():
        formatted = formatted.replace(old, new)
    
    return formatted

def validate_dataset(df: pd.DataFrame, required_columns: List[str]) -> List[str]:
    """
    Validate dataset has required columns.
    
    Args:
        df: Dataset DataFrame
        required_columns: List of required column names
        
    Returns:
        List of missing columns
    """
    return [col for col in required_columns if col not in df.columns]

def clean_text(text: str) -> str:
    """
    Clean text for processing.
    
    Args:
        text: Raw text
        
    Returns:
        Cleaned text
    """
    if not isinstance(text, str):
        text = str(text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove non-printable characters
    text = ''.join(char for char in text if char.isprintable())
    
    return text.strip()

def batch_process(items: List[Any], batch_size: int = 32):
    """
    Generator for processing items in batches.
    
    Args:
        items: List of items to process
        batch_size: Size of each batch
        
    Yields:
        Batches of items
    """
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if division by zero
        
    Returns:
        Result of division or default value
    """
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except (TypeError, ValueError):
        return default

def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Input text
        max_length: Maximum length
        suffix: Suffix to add if truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix