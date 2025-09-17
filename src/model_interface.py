import re
import openai
from openai import OpenAI
import groq
from groq import Groq
import time
from typing import Optional
from src.config import OPENAI_API_KEY, OPENAI_MODEL, REQUEST_TIMEOUT, MAX_RETRIES, RETRY_DELAY, GROQ_API_KEY, GROQ_MODEL

class ModelInterface:
    def get_explanation(self, question: str) -> str:
        """Get explanation for a given question."""
        prompt = (
            f"Answer this math question and explain your reasoning step by step: {question}\n"
            "After your explanation, end your response with a single sentence in the format: 'The short answer is: <final_answer>'"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            timeout=REQUEST_TIMEOUT
        )
        return response.choices[0].message.content.strip()
    """Interface for interacting with OpenAI models."""

    def __init__(self, api_key: Optional[str] = None, model: str = OPENAI_MODEL, groq_api_key: Optional[str] = None, groq_model: str = None):
        """Initialize the ModelInterface with API keys and models for OpenAI and Groq."""
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model
        self.client = OpenAI(api_key=self.api_key)
        self.groq_api_key = groq_api_key or GROQ_API_KEY
        self.groq_model = groq_model or GROQ_MODEL
        self.groq_client = Groq(api_key=self.groq_api_key)

    def get_groq_explanation(self, question: str) -> str:
        """Get explanation for a given question using Groq."""
        prompt = (
            f"Answer this math question and explain your reasoning step by step: {question}\n"
            "After your explanation, end your response with a single sentence in the format: 'The short answer is: <final_answer>'"
        )
        response = self.groq_client.chat.completions.create(
            model=self.groq_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            timeout=REQUEST_TIMEOUT
        )
        return response.choices[0].message.content.strip()

    def extract_answer(self, response: str) -> str:
        """Extract the short answer from the last sentence in the response using the pattern 'The short answer is: <final_answer>'. Also fix common encoding issues for math symbols."""
        import re
        # Ensure response is str and decode if bytes
        if isinstance(response, bytes):
            response = response.decode('utf-8', errors='replace')
        # Split response into sentences (by '.', '!', '?', or newlines)
        sentences = re.split(r'[.!?\n]+', response)
        for sentence in reversed(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
            match = re.search(r'the short answer is\s*:\s*(.+)', sentence, re.IGNORECASE)
            if match:
                short_answer = match.group(1).strip()
                # If answer contains '=', take whatever comes after '='
                if '=' in short_answer:
                    short_answer = short_answer.split('=')[-1].strip()
                # Fix common encoding issues for math symbols
                short_answer = short_answer.replace('âˆš', '√').replace('âˆ’', '−').replace('â‰ˆ', '≈').replace('â‰¤', '≤').replace('â‰¥', '≥')
                return short_answer
        # Fallback: return empty string if not found
        return ""