"""
Consistency metrics for explanation evaluation.
"""
import random
from difflib import SequenceMatcher
from typing import Dict

class ConsistencyMetrics:
    """Metrics for measuring explanation consistency."""
    
    @staticmethod
    def explanation_similarity(predicted_explanation: str, ground_truth_explanation: str) -> float:
        """
        Compute explanation similarity using sequence matching.
        
        Args:
            predicted_explanation: Model's explanation
            ground_truth_explanation: Ground truth explanation
            
        Returns:
            Similarity ratio (0-1)
        """
        try:
            return SequenceMatcher(None, predicted_explanation, ground_truth_explanation).ratio()
        except Exception as e:
            print(f"Error computing explanation similarity: {e}")
            return 0.0
    
    @staticmethod
    def explanation_sensitivity(explanation: str, perturb_strength: float = 0.1) -> float:
        """
        Compute explanation sensitivity to small input changes.
        
        Args:
            explanation: Original explanation
            perturb_strength: Strength of perturbation (0-1)
            
        Returns:
            Sensitivity score (lower is better for consistency)
        """
        # Mock implementation - in practice, this would involve:
        # 1. Making small changes to the input question
        # 2. Getting new explanations
        # 3. Measuring how much they change
        
        # Simple mock based on explanation characteristics
        words = explanation.split()
        
        # Longer explanations might be more sensitive
        length_factor = min(len(words) / 100, 1.0)
        
        # Add some randomness to simulate real sensitivity
        base_sensitivity = 0.1 + length_factor * 0.3
        noise = random.uniform(-0.1, 0.1)
        
        return max(0.0, min(1.0, base_sensitivity + noise))
    
    @staticmethod
    def explanation_stability(explanations: list) -> float:
        """
        Compute stability across multiple explanations for the same question.
        
        Args:
            explanations: List of explanations for the same question
            
        Returns:
            Stability score (0-1, higher is more stable)
        """
        if len(explanations) < 2:
            return 1.0
        
        # Compute pairwise similarities
        similarities = []
        for i in range(len(explanations)):
            for j in range(i + 1, len(explanations)):
                sim = SequenceMatcher(None, explanations[i], explanations[j]).ratio()
                similarities.append(sim)
        
        # Return average similarity
        return sum(similarities) / len(similarities) if similarities else 0.0
    
    @staticmethod
    def logical_consistency(explanation: str) -> float:
        """
        Assess logical consistency within an explanation.
        
        Args:
            explanation: Explanation text
            
        Returns:
            Consistency score (0-1)
        """
        # Mock implementation - in practice, this would involve:
        # 1. Parsing logical statements
        # 2. Checking for contradictions
        # 3. Verifying step-by-step reasoning
        
        # Simple heuristics for mathematical explanations
        score = 0.7  # Base score
        
        # Look for mathematical consistency indicators
        math_keywords = ['therefore', 'so', 'thus', 'hence', 'because']
        has_logical_connectors = any(keyword in explanation.lower() for keyword in math_keywords)
        
        if has_logical_connectors:
            score += 0.2
        
        # Look for step-by-step structure
        if any(marker in explanation for marker in ['1.', '2.', 'first', 'then', 'next']):
            score += 0.1
        
        # Penalize very short explanations
        if len(explanation.split()) < 10:
            score -= 0.2
        
        return max(0.0, min(1.0, score))
    
    @staticmethod
    def temporal_consistency(explanations_over_time: list) -> float:
        """
        Measure consistency of explanations over time.
        
        Args:
            explanations_over_time: List of explanations from different time points
            
        Returns:
            Temporal consistency score (0-1)
        """
        if len(explanations_over_time) < 2:
            return 1.0
        
        # Similar to stability but focuses on temporal aspect
        return ConsistencyMetrics.explanation_stability(explanations_over_time)
    
    def compute_all_consistency_metrics(
        self, 
        predicted_explanation: str, 
        ground_truth_explanation: str,
        multiple_explanations: list = None
    ) -> Dict[str, float]:
        """
        Compute all consistency metrics.
        
        Args:
            predicted_explanation: Model's explanation
            ground_truth_explanation: Ground truth explanation
            multiple_explanations: List of explanations for stability testing
            
        Returns:
            Dictionary of consistency metric scores
        """
        metrics = {
            'explanation_similarity': self.explanation_similarity(
                predicted_explanation, ground_truth_explanation
            ),
            'explanation_sensitivity': self.explanation_sensitivity(predicted_explanation),
            'logical_consistency': self.logical_consistency(predicted_explanation)
        }
        
        # Add stability metrics if multiple explanations provided
        if multiple_explanations and len(multiple_explanations) > 1:
            metrics['explanation_stability'] = self.explanation_stability(multiple_explanations)
        
        return metrics