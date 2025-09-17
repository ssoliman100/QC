"""
Data loading and preprocessing utilities.
"""
import pandas as pd
import os
from typing import Optional, Dict, Any
from config import DATA_PATH, SAMPLE_SIZE

class DataLoader:
    """Handles loading and preprocessing of the evaluation dataset."""
    
    def __init__(self, data_path: str = DATA_PATH):
        self.data_path = data_path
    
    def load_dataset(self, filename: str, sample_size: Optional[int] = SAMPLE_SIZE) -> pd.DataFrame:
        """Load dataset from CSV file."""
        filepath = os.path.join(self.data_path, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset file not found: {filepath}")
        
        df = pd.read_csv(filepath)
        
        # Validate required columns
        required_columns = ['question', 'complexity_level', 'math_type', 'short_answer', 'ground_truth_reasoning']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Sample if requested
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)
        
        # Clean data
        df = self._clean_data(df)
        return df
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the dataset."""
        # Remove rows with missing values in critical columns
        df = df.dropna(subset=['question', 'short_answer', 'ground_truth_reasoning'])
        
        # Convert answers to string and strip whitespace
        df['short_answer'] = df['short_answer'].astype(str).str.strip()
        df['ground_truth_reasoning'] = df['ground_truth_reasoning'].astype(str).str.strip()
        df['question'] = df['question'].astype(str).str.strip()
        
        # Reset index
        df = df.reset_index(drop=True)
        return df
    
    def get_sample_data(self) -> Dict[str, Any]:
        """Generate sample data for testing."""
        sample_data = {
            'question': [
                "Find the distance between points (1,2) and (4,6)?",
                "What is the derivative of x^2 + 3x + 1?",
                "Solve for x: 2x + 5 = 13"
            ],
            'complexity_level': ['medium', 'medium', 'easy'],
            'math_type': ['geometry', 'calculus', 'algebra'],
            'short_answer': ['5', '2x + 3', '4'],
            'ground_truth_reasoning': [
                "Distance formula: sqrt[(4-1)^2 + (6-2)^2] = sqrt[9+16] = sqrt[25] = 5.",
                "Using power rule: d/dx(x^2) = 2x, d/dx(3x) = 3, d/dx(1) = 0. So derivative is 2x + 3.",
                "Subtract 5 from both sides: 2x = 8. Divide by 2: x = 4."
            ]
        }
        return pd.DataFrame(sample_data)
    
    def create_sample_file(self, filename: str = "sample_dataset.csv") -> str:
        """Create a sample dataset file for testing."""
        sample_df = self.get_sample_data()
        filepath = os.path.join(self.data_path, filename)
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        sample_df.to_csv(filepath, index=False)
        return filepath