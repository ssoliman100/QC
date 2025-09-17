"""
Configuration file for the Explanation Evaluator project.
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-3.5-turbo"

# Groq Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"

# Data Configuration
DATA_PATH = "data/"
OUTPUT_PATH = "output/results/"
SAMPLE_SIZE = None  # Set to int for testing with subset, None for full dataset

# Evaluation Configuration
METRICS_TO_COMPUTE = [
    "jaccard_similarity",
    "causal_fidelity", 
    "efs_score",
    "prediction_drop",
    "sufficiency_score",
    "simulatability",
    "explanation_similarity",
    "sensitivity_score",
    "rouge",
    "bleu", 
    "bertscore",
    "counterfactual_score",
    "paraphrase_consistency"
]

# NLTK Downloads
NLTK_DOWNLOADS = ['punkt', 'punkt_tab']

# Model timeout and retry settings
REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_DELAY = 1