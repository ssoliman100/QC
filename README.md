# Explanation Evaluator 📊

A comprehensive toolkit for evaluating the quality of AI-generated explanations, specifically designed for mathematical problem-solving tasks.

## Features

- **Multi-dimensional Evaluation**: Assess explanations across multiple dimensions including fidelity, completeness, simulatability, consistency, text quality, and robustness
- **Dataset Processing**: Load and process CSV datasets with mathematical questions and ground truth answers
- **OpenAI Integration**: Generate explanations using OpenAI's language models
- **Comprehensive Metrics**: 15+ different evaluation metrics for thorough assessment
- **Batch Processing**: Efficiently evaluate entire datasets with progress tracking
- **Results Export**: Save detailed results and summary statistics in CSV and JSON formats

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd explanation_evaluator
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your OpenAI API key:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

Or create a `.env` file:
```
OPENAI_API_KEY=your-api-key-here
```

## Quick Start

1. **Create a sample dataset**:
```bash
python main.py --create-sample
```

2. **Run evaluation**:
```bash
python main.py --dataset sample_dataset.csv
```

3. **Run with custom parameters**:
```bash
python main.py --dataset your_dataset.csv --sample-size 50 --model gpt-4 --verbose
```

## Dataset Format

Your CSV dataset should include these columns:

- `question`: The mathematical question/problem
- `complexity_level`: Difficulty level (e.g., "easy", "medium", "hard")
- `math_type`: Type of mathematics (e.g., "algebra", "geometry", "calculus")
- `short_answer`: The correct answer
- `ground_truth_reasoning`: The correct explanation/reasoning

Example:
```csv
question,complexity_level,math_type,short_answer,ground_truth_reasoning
"Find the distance between points (1,2) and (4,6)?",medium,geometry,5,"Distance formula: sqrt[(4-1)^2 + (6-2)^2] = sqrt[9+16] = sqrt[25] = 5."
```

## Evaluation Metrics

### Fidelity Metrics
- **Jaccard Similarity**: Overlap between predicted and ground truth explanations
- **Causal Fidelity**: Whether perturbing explanations changes model outputs
- **EFS Score**: Explanation faithfulness score

### Completeness Metrics
- **Prediction Drop**: Performance decrease when explanations are removed
- **Sufficiency Score**: How well explanations alone predict answers
- **Necessity Score**: How much each explanation part is needed

### Simulatability Metrics
- **Simulatability**: Whether humans can reproduce model answers from explanations
- **Partial Simulatability**: Similarity for numerical answers

### Consistency Metrics
- **Explanation Similarity**: Consistency with ground truth reasoning
- **Sensitivity Score**: Robustness to small input changes
- **Logical Consistency**: Internal logical coherence

### Text Quality Metrics
- **ROUGE Scores**: N-gram overlap with reference explanations
- **BLEU Score**: Machine translation quality metric
- **BERTScore**: Semantic similarity using BERT embeddings
- **Readability/Fluency**: Text quality assessment

### Robustness Metrics
- **Counterfactual Score**: Consistency under hypothetical changes
- **Paraphrase Consistency**: Stability across paraphrased inputs
- **Adversarial Robustness**: Resistance to adversarial perturbations

## Project Structure

```
explanation_evaluator/
├── main.py                 # Main evaluation script
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── src/
│   ├── data_loader.py     # Dataset loading utilities
│   ├── model_interface.py # OpenAI model interface
│   ├── evaluator.py       # Main evaluation engine
│   ├── utils.py           # Utility functions
│   └── metrics/           # Evaluation metrics
│       ├── fidelity_metrics.py
│       ├── completeness_metrics.py
│       ├── simulatability_metrics.py
│       ├── consistency_metrics.py
│       ├── text_quality_metrics.py
│       └── robustness_metrics.py
├── tests/                 # Unit tests
├── data/                  # Dataset files
└── output/results/        # Evaluation results
```

## Usage Examples

### Basic Evaluation
```bash
python main.py --dataset my_math_problems.csv
```

### Limited Sample Size
```bash
python main.py --dataset large_dataset.csv --sample-size 100
```

### Different Model
```bash
python main.py --dataset problems.csv --model gpt-4
```

### Verbose Output
```bash
python main.py --dataset problems.csv --verbose
```

### Custom Output File
```bash
python main.py --dataset problems.csv --output my_evaluation_results.csv
```

## Configuration

Modify `config.py` to customize:

- OpenAI model settings
- Evaluation metrics to compute
- File paths and directories
- Request timeout and retry settings

## Results

The evaluator generates:

1. **Detailed Results CSV**: Individual scores for each sample
2. **Summary JSON**: Aggregate statistics and breakdowns
3. **Console Report**: Formatted summary with key insights

Sample console output:
```
📊 EXPLANATION EVALUATION RESULTS
============================================================
Total Samples: 100
Successful Evaluations: 98
Success Rate: 98.0%

📈 Metric Averages:
  jaccard_similarity       : 0.652 (±0.123)
  causal_fidelity          : 0.789 (±0.089)
  simulatability           : 0.870 (±0.156)
  ...

🎯 Performance by Complexity:
  easy            : 45 samples, Avg Simulatability: 0.933
  medium          : 35 samples, Avg Simulatability: 0.857
  hard            : 20 samples, Avg Simulatability: 0.750
```

## Testing

Run the unit tests:
```bash
python -m pytest tests/
```

Or run the test module directly:
```bash
python tests/test_evaluator.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add your improvements
4. Include tests for new functionality
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Citation

If you use this tool in your research, please cite:

```bibtex
@software{explanation_evaluator,
  title={Explanation Evaluator: A Toolkit for AI Explanation Assessment},