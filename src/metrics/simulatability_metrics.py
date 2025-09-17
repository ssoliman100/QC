"""
Simulatability metrics for explanation evaluation.
"""
import re
from typing import Callable, List

class SimulatabilityMetrics:
    """Metrics for measuring how simulatable the ground truth answer is from predicted explanations."""
    
    @staticmethod
    def compute_simulatability(
        questions: List[str],
        predicted_answers: List[str],
        ground_truth_answers: List[str],
        predicted_explanations: List[str],
        ground_truth_explanations: List[str],
        guess_fn: Callable[[str, str], str]
    ) -> float:
        """
        Compute simulatability score as fraction of ground truth answers guessed correctly 
        from predicted explanations.

        Args:
            questions: List of original questions/prompts.
            predicted_answers: List of model's predicted answers (not directly used here).
            ground_truth_answers: List of correct answers.
            predicted_explanations: List of model's explanations.
            ground_truth_explanations: List of reference explanations (not used in computation).
            guess_fn: Function taking (question, explanation) → guessed answer.

        Returns:
            Simulatability score as a fraction between 0 and 1.
        """
        total = len(ground_truth_answers)
        if total == 0:
            return 0.0
        
        correct = 0
        for q, pred_ans, true_ans, pred_exp, gt_exp in zip(
            questions, predicted_answers, ground_truth_answers,
            predicted_explanations, ground_truth_explanations
        ):
            guessed_answer = guess_fn(q, pred_exp)
            guess_clean = SimulatabilityMetrics._clean_answer(guessed_answer)
            truth_clean = SimulatabilityMetrics._clean_answer(true_ans)
            if guess_clean == truth_clean:
                correct += 1
        
        return correct / total

    @staticmethod
    def _clean_answer(answer: str) -> str:
        """Clean and normalize an answer for comparison."""
        if not isinstance(answer, str):
            answer = str(answer)
        
        # Remove punctuation and lowercase
        answer = re.sub(r'[.,!?;:]', '', answer)
        answer = answer.strip().lower()
        
        # Remove common stop words
        words_to_remove = ['the', 'a', 'an', 'is', 'are', 'equals', 'equal']
        words = [w for w in answer.split() if w not in words_to_remove]
        
        return ' '.join(words)
