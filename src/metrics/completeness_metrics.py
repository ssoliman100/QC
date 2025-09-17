"""
Completeness metrics for explanation evaluation.
"""
import random
from typing import Dict

class CompletenessMetrics:
    """Metrics for measuring explanation completeness."""
    
    @staticmethod
    def prediction_drop(
        accuracy_with_explanation: float,
        accuracy_without_explanation: float
    ) -> float:
        """
        Compute prediction drop using the formula:
        (accuracy_with_explanation - accuracy_without_explanation) / accuracy_with_explanation
        
        Args:
            accuracy_with_explanation: Accuracy when explanation is provided
            accuracy_without_explanation: Accuracy without explanation
        Returns:
            Prediction drop score (0-1)
        """
        if accuracy_with_explanation == 0:
            return 0.0
        drop = (accuracy_with_explanation - accuracy_without_explanation) / accuracy_with_explanation
        return max(0.0, min(drop, 1.0))
    
    @staticmethod
    def sufficiency_score(predicted_answer: str, explanation: str, ground_truth_answer: str) -> float:
        """
        Compute sufficiency score — measures if the explanation alone is enough
        to correctly predict the answer.

        Args:
            predicted_answer: Model's predicted answer
            explanation: Model's explanation (text only, no question)
            ground_truth_answer: Correct answer

        Returns:
            float: Sufficiency score between 0 and 1
        """
        from difflib import SequenceMatcher
        # Normalize strings
        exp_clean = explanation.strip().lower()
        gt_clean = ground_truth_answer.strip().lower()

        # Simple check: Does explanation contain the ground truth answer directly?
        if gt_clean in exp_clean:
            return 1.0

        # Otherwise, measure similarity between explanation and ground truth
        similarity = SequenceMatcher(None, exp_clean, gt_clean).ratio()

        # Optional: Boost score if predicted answer matches ground truth
        if predicted_answer.strip().lower() == gt_clean:
            similarity = max(similarity, 0.8)

        return round(similarity, 4)
    
    @staticmethod
    def necessity_score(predicted_answer: str, explanation: str, ground_truth_answer: str) -> float:
        """
        Compute necessity score — measures how essential the explanation is 
        for supporting the predicted answer.

        Args:
            predicted_answer (str): Model's predicted answer
            explanation (str): Model's explanation
            ground_truth_answer (str): Correct answer

        Returns:
            float: Necessity score between 0 and 1
        """
        from typing import List
        from difflib import SequenceMatcher

        pred_clean = predicted_answer.strip().lower()
        gt_clean = ground_truth_answer.strip().lower()
        exp_sentences = [s.strip().lower() for s in explanation.split('.') if s.strip()]
        
        if not exp_sentences:
            return 0.0

        def sim(a, b):
            return SequenceMatcher(None, a, b).ratio()

        # Full explanation similarity with ground truth
        baseline = sim(" ".join(exp_sentences), gt_clean)

        # If prediction itself is correct, boost baseline importance
        if pred_clean == gt_clean:
            baseline = max(baseline, 0.8)

        # Systematically remove sentences and measure impact
        drops: List[float] = []
        for i in range(len(exp_sentences)):
            reduced_exp = " ".join(exp_sentences[:i] + exp_sentences[i+1:])
            reduced_sim = sim(reduced_exp, gt_clean)
            drop = max(0.0, baseline - reduced_sim)
            drops.append(drop)

        # Necessity = average relative drop normalized by baseline
        if baseline > 0:
            necessity = sum(drops) / (len(drops) * baseline)
        else:
            necessity = 0.0

        return round(min(1.0, necessity), 4)
    
    def compute_all_completeness_metrics(
        self,
        accuracy_with_explanation: float,
        accuracy_without_explanation: float,
        predicted_answer: str,
        explanation: str,
        ground_truth_answer: str
    ) -> Dict[str, float]:
        """
        Compute all completeness metrics.
        
        Args:
            accuracy_with_explanation: Accuracy when explanation is provided
            accuracy_without_explanation: Accuracy without explanation
            predicted_answer: Model's predicted answer
            explanation: Model's explanation
            ground_truth_answer: Correct answer
        Returns:
            Dictionary of completeness metric scores
        """
        return {
            'prediction_drop': self.prediction_drop(accuracy_with_explanation, accuracy_without_explanation),
            'sufficiency_score': self.sufficiency_score(predicted_answer, explanation, ground_truth_answer),
            'necessity_score': self.necessity_score(predicted_answer, explanation, ground_truth_answer)
        }