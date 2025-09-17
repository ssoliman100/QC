import os

# Path to data directory
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data')
# Path to output directory
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), 'output')
# Default OpenAI API key (can be overridden by env or CLI)
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
# Default sample size
SAMPLE_SIZE = None

# Additional config for model_interface.py compatibility
OPENAI_MODEL = 'gpt-3.5-turbo'
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_DELAY = 5

# NLTK resources to download (for utils.py)
NLTK_DOWNLOADS = [
    'punkt',
    'wordnet',
    'omw-1.4',
    'stopwords',
]
