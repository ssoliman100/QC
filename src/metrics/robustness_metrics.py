"""
Robustness metrics for explanation evaluation.
"""
import random
import re
from typing import Dict, List

class RobustnessMetrics:
    """Metrics for measuring explanation robustness."""
    
    @staticmethod
    def counterfactual_score(question: str, explanation: str) -> float:
        """
        Mock counterfactual robustness score.
        
        Args:
            question: Original question
            explanation: Model's explanation
            
        Returns:
            Counterfactual robustness score (0-1)
        """
        # Mock implementation - in practice, this would involve:
        # 1. Creating counterfactual questions (small perturbations)
        # 2. Getting explanations for perturbed questions
        # 3. Measuring consistency with original explanation
        
        # Simple heuristic based on explanation characteristics
        explanation_words = len(explanation.split())
        question_complexity = len(question.split())
        
        # Longer, more detailed explanations might be more robust
        detail_score = min(explanation_words / 50, 1.0)
        
        # Add some controlled randomness
        base_score = 0.5 + detail_score * 0.3
        noise = random.uniform(-0.1, 0.1)
        
        return max(0.0, min(1.0, base_score + noise))
    
    @staticmethod
    def paraphrase_consistency(question: str, explanation: str) -> float:
        """
        Mock paraphrase consistency score.
        
        Args:
            question: Original question
            explanation: Model's explanation
            
        Returns:
            Paraphrase consistency score (0-1)
        """
        # Mock implementation - in practice, this would involve:
        # 1. Paraphrasing the original question
        # 2. Getting explanations for paraphrased questions
        # 3. Measuring consistency across paraphrases
        
        # Simple heuristic
        has_key_math_terms = any(term in explanation.lower() for term in [
            'formula', 'equation', 'calculate', 'solve', 'step', 'therefore'
        ])
        
        base_score = 0.8 if has_key_math_terms else 0.6
        
        # Add some variability
        noise = random.uniform(-0.15, 0.15)
        return max(0.0, min(1.0, base_score + noise))
    
    @staticmethod
    def adversarial_robustness(explanation: str) -> float:
        """
        Mock adversarial robustness score.
        
        Args:
            explanation: Model's explanation
            
        Returns:
            Adversarial robustness score (0-1)
        """
        # Mock implementation - measures how well explanation holds up
        # under adversarial perturbations
        
        # Simple heuristic based on explanation structure
        sentences = explanation.split('.')
        sentence_count = len([s for s in sentences if s.strip()])
        
        # Multi-step explanations might be more robust
        if sentence_count >= 3:
            structure_score = 0.8
        elif sentence_count >= 2:
            structure_score = 0.6
        else:
            structure_score = 0.4
        
        # Check for mathematical rigor
        has_numbers = bool(re.search(r'\d+', explanation))
        has_operations = any(op in explanation for op in ['+', '-', '*', '/', '='])
        rigor_score = 0.2 * (has_numbers + has_operations)
        
        total_score = structure_score + rigor_score
        return min(1.0, total_score)
    
    @staticmethod
    def noise_sensitivity(explanation: str) -> float:
        """
        Measure sensitivity to noise in input.
        
        Args:
            explanation: Model's explanation
            
        Returns:
            Noise sensitivity score (lower is better, 0-1)
        """
        # Mock implementation - in practice, this would involve:
        # 1. Adding noise to the input question
        # 2. Measuring how much the explanation changes
        
        # Simple heuristic: longer explanations might be more sensitive
        word_count = len(explanation.split())
        
        if word_count > 100:
            return 0.7  # High sensitivity
        elif word_count > 50:
            return 0.5  # Medium sensitivity
        else:
            return 0.3  # Low sensitivity
    
    @staticmethod
    def domain_transfer_robustness(explanation: str, source_domain: str = "math") -> float:
        """
        Mock domain transfer robustness.
        
        Args:
            explanation: Model's explanation
            source_domain: Source domain of the explanation
            
        Returns:
            Domain transfer robustness score (0-1)
        """
        # Mock implementation - measures how well explanation patterns
        # transfer across different domains
        
        # Check for domain-specific vs general reasoning patterns
        general_reasoning_words = [
            'because', 'therefore', 'since', 'thus', 'hence', 'so',
            'first', 'then', 'next', 'finally', 'step', 'process'
        ]
        
        domain_specific_words = [
            'formula', 'equation', 'calculate', 'derivative', 'integral',
            'theorem', 'proof', 'axiom', 'geometry', 'algebra'
        ]
        
        general_count = sum(1 for word in general_reasoning_words 
                          if word in explanation.lower())
        specific_count = sum(1 for word in domain_specific_words 
                           if word in explanation.lower())
        
        # Higher ratio of general to specific reasoning suggests better transfer
        total_reasoning = general_count + specific_count
        if total_reasoning == 0:
            return 0.5
        
        general_ratio = general_count / total_reasoning
        return min(1.0, 0.3 + general_ratio * 0.7)
    
    def compute_all_robustness_metrics(
        self, 
        question: str, 
        explanation: str,
        domain: str = "math"
    ) -> Dict[str, float]:
        """
        Compute all robustness metrics.
        
        Args:
            question: Original question
            explanation: Model's explanation
            domain: Domain of the problem
            
        Returns:
            Dictionary of robustness metric scores
        """
        return {
            'counterfactual_score': self.counterfactual_score(question, explanation),
            'paraphrase_consistency': self.paraphrase_consistency(question, explanation),
            'adversarial_robustness': self.adversarial_robustness(explanation),
            'noise_sensitivity': self.noise_sensitivity(explanation),
            'domain_transfer_robustness': self.domain_transfer_robustness(explanation, domain)
        }