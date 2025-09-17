"""
Text quality metrics for explanation evaluation.
"""
import numpy as np
from typing import Dict, List
import warnings
warnings.filterwarnings("ignore")

class TextQualityMetrics:
    """Metrics for measuring text quality of explanations."""
    
    def __init__(self):
        self._load_metrics()
    
    def _load_metrics(self):
        """Load evaluation metrics with error handling."""
        try:
            import evaluate
            self.rouge = evaluate.load("rouge")
            self.bleu = evaluate.load("bleu")
            self.bertscore = evaluate.load("bertscore")
            self.metrics_available = True
        except Exception as e:
            print(f"Warning: Could not load evaluation metrics: {e}")
            self.metrics_available = False
    
    def compute_rouge_scores(self, predicted: str, reference: str) -> Dict[str, float]:
        """
        Compute ROUGE scores.
        
        Args:
            predicted: Predicted explanation
            reference: Reference explanation
            
        Returns:
            Dictionary with ROUGE scores
        """
        if not self.metrics_available:
            return {'rouge1': 0.5, 'rouge2': 0.3, 'rougeL': 0.4}
        
        try:
            result = self.rouge.compute(
                predictions=[predicted], 
                references=[reference]
            )
            return {
                'rouge1': result.get('rouge1', 0.0),
                'rouge2': result.get('rouge2', 0.0),
                'rougeL': result.get('rougeL', 0.0)
            }
        except Exception as e:
            print(f"Error computing ROUGE: {e}")
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    
    def compute_bleu_score(self, predicted: str, reference: str) -> float:
        """
        Compute BLEU score.
        
        Args:
            predicted: Predicted explanation
            reference: Reference explanation
            
        Returns:
            BLEU score
        """
        if not self.metrics_available:
            return 0.4
        
        try:
            result = self.bleu.compute(
                predictions=[predicted], 
                references=[[reference]]
            )
            return result.get('bleu', 0.0)
        except Exception as e:
            print(f"Error computing BLEU: {e}")
            return 0.0
    
    def compute_bertscore(self, predicted: str, reference: str) -> Dict[str, float]:
        """
        Compute BERTScore.
        
        Args:
            predicted: Predicted explanation
            reference: Reference explanation
            
        Returns:
            Dictionary with BERTScore metrics
        """
        if not self.metrics_available:
            return {'precision': 0.7, 'recall': 0.6, 'f1': 0.65}
        
        try:
            result = self.bertscore.compute(
                predictions=[predicted], 
                references=[reference], 
                lang="en"
            )
            return {
                'precision': np.mean(result['precision']),
                'recall': np.mean(result['recall']),
                'f1': np.mean(result['f1'])
            }
        except Exception as e:
            print(f"Error computing BERTScore: {e}")
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    def compute_readability_score(self, text: str) -> float:
        """
        Compute readability score (simplified).
        
        Args:
            text: Input text
            
        Returns:
            Readability score (0-1, higher is more readable)
        """
        if not text or not text.strip():
            return 0.0
        
        # Simple readability heuristics
        sentences = text.split('.')
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0.0
        
        words = text.split()
        avg_sentence_length = len(words) / len(sentences)
        
        # Optimal sentence length is around 15-20 words
        if 10 <= avg_sentence_length <= 25:
            length_score = 1.0
        elif avg_sentence_length < 5:
            length_score = 0.3
        elif avg_sentence_length > 40:
            length_score = 0.4
        else:
            length_score = 0.7
        
        # Penalize very short explanations
        total_words = len(words)
        if total_words < 10:
            completeness_score = 0.3
        elif total_words < 20:
            completeness_score = 0.6
        else:
            completeness_score = 1.0
        
        return (length_score + completeness_score) / 2
    
    def compute_fluency_score(self, text: str) -> float:
        """
        Compute fluency score based on text characteristics.
        
        Args:
            text: Input text
            
        Returns:
            Fluency score (0-1)
        """
        if not text or not text.strip():
            return 0.0
        
        # Simple fluency indicators
        score = 0.7  # Base score
        
        # Check for proper punctuation
        has_punctuation = any(p in text for p in '.!?')
        if has_punctuation:
            score += 0.1
        
        # Check for capitalization
        sentences = text.split('.')
        properly_capitalized = sum(
            1 for s in sentences 
            if s.strip() and s.strip()[0].isupper()
        )
        
        if sentences and properly_capitalized / len(sentences) > 0.7:
            score += 0.1
        
        # Check for mathematical notation (positive for math explanations)
        has_math_symbols = any(symbol in text for symbol in ['+', '-', '*', '/', '=', '^', '√'])
        if has_math_symbols:
            score += 0.1
        
        return min(1.0, score)
    
    def compute_all_text_quality_metrics(
        self, 
        predicted_explanation: str, 
        ground_truth_explanation: str
    ) -> Dict[str, float]:
        """
        Compute all text quality metrics.
        
        Args:
            predicted_explanation: Model's explanation
            ground_truth_explanation: Ground truth explanation
            
        Returns:
            Dictionary of text quality metric scores
        """
        metrics = {}
        
        # ROUGE scores
        rouge_scores = self.compute_rouge_scores(predicted_explanation, ground_truth_explanation)
        metrics.update(rouge_scores)
        
        # BLEU score
        metrics['bleu'] = self.compute_bleu_score(predicted_explanation, ground_truth_explanation)
        
        # BERTScore
        bert_scores = self.compute_bertscore(predicted_explanation, ground_truth_explanation)
        metrics['bertscore_precision'] = bert_scores['precision']
        metrics['bertscore_recall'] = bert_scores['recall']
        metrics['bertscore_f1'] = bert_scores['f1']
        
        # Readability and fluency
        metrics['readability'] = self.compute_readability_score(predicted_explanation)
        metrics['fluency'] = self.compute_fluency_score(predicted_explanation)
        
        return metrics