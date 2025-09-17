"""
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
from .metrics.completeness_metrics import CompletenessMetrics
from .metrics.consistency_metrics import ConsistencyMetrics
from .metrics.text_quality_metrics import TextQualityMetrics
from .metrics.robustness_metrics import RobustnessMetrics
from config import OUTPUT_PATH

class ExplanationEvaluator:
    """Main class for evaluating explanation quality."""
    
    def __init__(self, model_interface: Optional[ModelInterface] = None):
        self.model_interface = model_interface or ModelInterface()
        self.fidelity_metrics = FidelityMetrics()
        self.simulatability_metrics = SimulatabilityMetrics()
        self.completeness_metrics = CompletenessMetrics()  # Placeholder for completeness metrics if needed
        self.consistency_metrics = ConsistencyMetrics()
        self.text_quality_metrics = TextQualityMetrics()
        self.robustness_metrics = RobustnessMetrics()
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
            # Get OpenAI prediction and explanation
            response_openai = self.model_interface.get_explanation(question)
            predicted_answer_openai = self.model_interface.extract_answer(response_openai)
            predicted_explanation_openai = response_openai

            # Get Groq prediction and explanation
            response_groq = self.model_interface.get_groq_explanation(question)
            predicted_answer_groq = self.model_interface.extract_answer(response_groq)
            predicted_explanation_groq = response_groq

            # Store both sets of results
            results['predicted_answer_openai'] = predicted_answer_openai
            results['predicted_explanation_openai'] = predicted_explanation_openai
            results['predicted_answer_groq'] = predicted_answer_groq
            results['predicted_explanation_groq'] = predicted_explanation_groq
            
            # Compute metrics for OpenAI
            results['jaccard_similarity_openai'] = self.fidelity_metrics.jaccard_similarity(
                predicted_explanation_openai, ground_truth_reasoning
            )
            results['simulatability_openai'] = self.simulatability_metrics.compute_simulatability(
                [question],
                [predicted_answer_openai],
                [ground_truth_answer],
                [predicted_explanation_openai],
                [ground_truth_reasoning],
                lambda q, exp: self.model_interface.extract_answer(exp)
            )
            # Calculate accuracy for OpenAI with explanation
            accuracy_with_explanation_openai = float(predicted_answer_openai.strip().lower() == ground_truth_answer.strip().lower())
            # Run OpenAI model without explanation
            response_openai_no_exp = self.model_interface.get_explanation(question)
            predicted_answer_openai_no_exp = self.model_interface.extract_answer(response_openai_no_exp)
            accuracy_without_explanation_openai = float(predicted_answer_openai_no_exp.strip().lower() == ground_truth_answer.strip().lower())
            results['prediction_drop_openai'] = self.completeness_metrics.prediction_drop(
                accuracy_with_explanation_openai,
                accuracy_without_explanation_openai
            )
            results['sufficiency_score_openai'] = self.completeness_metrics.sufficiency_score(
                predicted_answer_openai, predicted_explanation_openai, ground_truth_answer
            )
            results['necessity_score_openai'] = self.completeness_metrics.necessity_score(
                predicted_answer_openai, predicted_explanation_openai, ground_truth_answer
            )
            results['explanation_similarity_openai'] = self.consistency_metrics.explanation_similarity(
                predicted_answer_openai, ground_truth_answer
            )
            results['explanation_sensitivity_openai'] = self.consistency_metrics.explanation_sensitivity(
                predicted_explanation_openai
            )
            # Remove per-row logical_consistency_openai
            text_quality_dict_openai = self.text_quality_metrics.compute_all_text_quality_metrics(
                predicted_explanation_openai, ground_truth_reasoning
            )
            results.update({f"text_quality_openai_{k}": v for k, v in text_quality_dict_openai.items()})

            robustness_dict_openai = self.robustness_metrics.compute_all_robustness_metrics(
                predicted_answer_openai, ground_truth_answer
            )
            results.update({f"robustness_openai_{k}": v for k, v in robustness_dict_openai.items()})

            # Compute metrics for Groq
            results['jaccard_similarity_groq'] = self.fidelity_metrics.jaccard_similarity(
                predicted_explanation_groq, ground_truth_reasoning
            )
            results['simulatability_groq'] = self.simulatability_metrics.compute_simulatability(
                [question],
                [predicted_answer_groq],
                [ground_truth_answer],
                [predicted_explanation_groq],
                [ground_truth_reasoning],
                lambda q, exp: self.model_interface.extract_answer(exp)
            )
            # Calculate accuracy for Groq with explanation
            accuracy_with_explanation_groq = float(predicted_answer_groq.strip().lower() == ground_truth_answer.strip().lower())
            # Run Groq model without explanation
            response_groq_no_exp = self.model_interface.get_groq_explanation(question)
            predicted_answer_groq_no_exp = self.model_interface.extract_answer(response_groq_no_exp)
            accuracy_without_explanation_groq = float(predicted_answer_groq_no_exp.strip().lower() == ground_truth_answer.strip().lower())
            results['prediction_drop_groq'] = self.completeness_metrics.prediction_drop(
                accuracy_with_explanation_groq,
                accuracy_without_explanation_groq
            )
            results['sufficiency_score_groq'] = self.completeness_metrics.sufficiency_score(
                predicted_answer_groq, predicted_explanation_groq, ground_truth_answer
            )
            results['necessity_score_groq'] = self.completeness_metrics.necessity_score(
                predicted_answer_groq, predicted_explanation_groq, ground_truth_answer
            )
            results['explanation_similarity_groq'] = self.consistency_metrics.explanation_similarity(
                predicted_answer_groq, ground_truth_answer
            )
            results['explanation_sensitivity_groq'] = self.consistency_metrics.explanation_sensitivity(
                predicted_explanation_groq
            )
            # Remove per-row logical_consistency_groq
            text_quality_dict_groq = self.text_quality_metrics.compute_all_text_quality_metrics(
                predicted_explanation_groq, ground_truth_reasoning
            )
            results.update({f"text_quality_groq_{k}": v for k, v in text_quality_dict_groq.items()})

            robustness_dict_groq = self.robustness_metrics.compute_all_robustness_metrics(
                predicted_answer_groq, ground_truth_answer
            )
            results.update({f"robustness_groq_{k}": v for k, v in robustness_dict_groq.items()})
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
        accuracy_with_explanation_openai = []
        accuracy_without_explanation_openai = []
        accuracy_with_explanation_groq = []
        accuracy_without_explanation_groq = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating samples"):
            sample_result = self.evaluate_single_sample(row)
            results.append(sample_result)
            accuracy_with_explanation_openai.append(sample_result.get('accuracy_with_explanation_openai', 0.0))
            accuracy_without_explanation_openai.append(sample_result.get('accuracy_without_explanation_openai', 0.0))
            accuracy_with_explanation_groq.append(sample_result.get('accuracy_with_explanation_groq', 0.0))
            accuracy_without_explanation_groq.append(sample_result.get('accuracy_without_explanation_groq', 0.0))

        # Calculate overall metrics for OpenAI
        openai_acc_with = sum(accuracy_with_explanation_openai) / len(accuracy_with_explanation_openai) if accuracy_with_explanation_openai else 0.0
        openai_acc_without = sum(accuracy_without_explanation_openai) / len(accuracy_without_explanation_openai) if accuracy_without_explanation_openai else 0.0
        prediction_drop_openai = self.completeness_metrics.prediction_drop(openai_acc_with, openai_acc_without)
        overall_accuracy_openai = openai_acc_with
        # Calculate overall sufficiency_score for OpenAI
        predicted_answers_openai = [r['predicted_answer_openai'] for r in results]
        predicted_explanations_openai = [r['predicted_explanation_openai'] for r in results]
        ground_truth_answers = [r['ground_truth_answer'] for r in results]
        overall_completeness_openai = self.completeness_metrics.sufficiency_score(
            ' '.join(predicted_answers_openai),
            ' '.join(predicted_explanations_openai),
            ' '.join(ground_truth_answers)
        ) if results else 0.0
        # Calculate aggregate consistency metrics for OpenAI
        explanations_openai = [r['predicted_explanation_openai'] for r in results]
        overall_consistency_openai = float(pd.DataFrame(results)['explanation_similarity_openai'].mean()) if results else 0.0
        overall_explanation_stability_openai = self.consistency_metrics.explanation_stability(explanations_openai) if results else 0.0
        overall_logical_consistency_openai = self.consistency_metrics.logical_consistency(' '.join(explanations_openai)) if results else 0.0
        overall_temporal_consistency_openai = self.consistency_metrics.temporal_consistency(explanations_openai) if results else 0.0

        # Calculate overall metrics for Groq
        groq_acc_with = sum(accuracy_with_explanation_groq) / len(accuracy_with_explanation_groq) if accuracy_with_explanation_groq else 0.0
        groq_acc_without = sum(accuracy_without_explanation_groq) / len(accuracy_without_explanation_groq) if accuracy_without_explanation_groq else 0.0
        prediction_drop_groq = self.completeness_metrics.prediction_drop(groq_acc_with, groq_acc_without)
        overall_accuracy_groq = groq_acc_with
        # Calculate overall sufficiency_score for Groq
        predicted_answers_groq = [r['predicted_answer_groq'] for r in results]
        predicted_explanations_groq = [r['predicted_explanation_groq'] for r in results]
        overall_completeness_groq = self.completeness_metrics.sufficiency_score(
            ' '.join(predicted_answers_groq),
            ' '.join(predicted_explanations_groq),
            ' '.join(ground_truth_answers)
        ) if results else 0.0
        # Calculate aggregate consistency metrics for Groq
        explanations_groq = [r['predicted_explanation_groq'] for r in results]
        overall_consistency_groq = float(pd.DataFrame(results)['explanation_similarity_groq'].mean()) if results else 0.0
        overall_explanation_stability_groq = self.consistency_metrics.explanation_stability(explanations_groq) if results else 0.0
        overall_logical_consistency_groq = self.consistency_metrics.logical_consistency(' '.join(explanations_groq)) if results else 0.0
        overall_temporal_consistency_groq = self.consistency_metrics.temporal_consistency(explanations_groq) if results else 0.0

        # Add overall metrics to all rows for reporting
        for r in results:
            r['overall_prediction_drop_openai'] = prediction_drop_openai
            r['overall_prediction_drop_groq'] = prediction_drop_groq
            r['overall_accuracy_openai'] = overall_accuracy_openai
            r['overall_accuracy_groq'] = overall_accuracy_groq
            r['overall_completeness_openai'] = overall_completeness_openai
            r['overall_completeness_groq'] = overall_completeness_groq
            r['overall_consistency_openai'] = overall_consistency_openai
            r['overall_consistency_groq'] = overall_consistency_groq
            r['overall_explanation_stability_openai'] = overall_explanation_stability_openai
            r['overall_explanation_stability_groq'] = overall_explanation_stability_groq
            r['overall_logical_consistency_openai'] = overall_logical_consistency_openai
            r['overall_logical_consistency_groq'] = overall_logical_consistency_groq
            r['overall_temporal_consistency_openai'] = overall_temporal_consistency_openai
            r['overall_temporal_consistency_groq'] = overall_temporal_consistency_groq

        return pd.DataFrame(results)
    
    def save_results(self, results_df: pd.DataFrame, filename: Optional[str] = None) -> str:
        """Save evaluation results to file and export each metric type to separate files/folders."""
        os.makedirs(OUTPUT_PATH, exist_ok=True)
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"evaluation_results_{timestamp}.csv"
        filepath = os.path.join(OUTPUT_PATH, filename)
        results_df.to_csv(filepath, index=False, encoding='utf-8')
        print(f"Results saved to: {filepath}")

        # Export each metric type to its own folder/file
        metric_map = {
            'completeness': [
                'prediction_drop_openai', 'prediction_drop_groq',
                'sufficiency_score_openai', 'sufficiency_score_groq',
                'necessity_score_openai', 'necessity_score_groq'
            ],
            'consistency': [
                'explanation_similarity_openai', 'explanation_similarity_groq',
                'explanation_sensitivity_openai', 'explanation_sensitivity_groq',
                'explanation_stability_openai', 'explanation_stability_groq',
                'logical_consistency_openai', 'logical_consistency_groq',
                'temporal_consistency_openai', 'temporal_consistency_groq'
            ],
            'fidelity': [
                'jaccard_similarity_openai', 'jaccard_similarity_groq'
            ],
            'simulatability': [
                'simulatability_openai', 'simulatability_groq'
            ],
            'text_quality': [
                col for col in results_df.columns if col.startswith('text_quality_')
            ],
            'robustness': [
                col for col in results_df.columns if col.startswith('robustness_')
            ]
        }

        extra_cols = [
            'ground_truth_answer', 'ground_truth_reasoning', 'complexity_level', 'math_type',
            'predicted_answer_openai', 'predicted_explanation_openai',
            'predicted_answer_groq', 'predicted_explanation_groq'
        ]
        for metric_type, metric_cols in metric_map.items():
            metric_folder = os.path.join(OUTPUT_PATH, 'metrics', metric_type)
            os.makedirs(metric_folder, exist_ok=True)
            selected_cols = ['question'] + extra_cols + [col for col in metric_cols if col in results_df.columns]
            metric_df = results_df[[col for col in selected_cols if col in results_df.columns]].copy()
            metric_filename = f"{metric_type}_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            metric_path = os.path.join(metric_folder, metric_filename)
            metric_df.to_csv(metric_path, index=False, encoding='utf-8')
            print(f"{metric_type.capitalize()} metrics saved to: {metric_path}")
        return filepath
    
    def print_summary_report(self, results_df: pd.DataFrame):
        """Print a formatted summary report."""
        print("\n" + "="*60)
        print("📊 EXPLANATION EVALUATION RESULTS")
        print("="*60)
        
        total_samples = len(results_df)
        successful = len(results_df[~results_df.get('error', pd.Series([False] * len(results_df)))])
        
        print(f"Total Samples: {total_samples}")
        print(f"Successful Evaluations: {successful}")
        print(f"Success Rate: {successful/total_samples*100:.1f}%")
        
        # Print metric averages if available
        if 'jaccard_similarity' in results_df.columns:
            print(f"\nAverage Jaccard Similarity: {results_df['jaccard_similarity'].mean():.3f}")
        if 'simulatability' in results_df.columns:
            print(f"Average Simulatability: {results_df['simulatability'].mean():.3f}")
        if 'completeness' in results_df.columns:
            print(f"Average Completeness: {results_df['completeness'].mean():.3f}")
        if 'consistency' in results_df.columns:
            print(f"Average Consistency: {results_df['consistency'].mean():.3f}")
        if 'text_quality' in results_df.columns:
            print(f"Average Text Quality: {results_df['text_quality'].mean():.3f}")
        if 'robustness' in results_df.columns:
            print(f"Average Robustness: {results_df['robustness'].mean():.3f}")
        print("="*60)