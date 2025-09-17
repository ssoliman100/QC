import re
import openai
from openai import OpenAI
import time
from typing import Optional
from config import OPENAI_API_KEY, OPENAI_MODEL, REQUEST_TIMEOUT, MAX_RETRIES, RETRY_DELAY

class ModelInterface:
    """Interface for interacting with OpenAI models."""

    def __init__(self, api_key: Optional[str] = None, model: str = OPENAI_MODEL):
        """Initialize the ModelInterface with API key and model."""
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model
        self.client = OpenAI(api_key=self.api_key)

    def extract_answer(self, response: str) -> str:
        """Extract the final answer from model response."""
        
        # Method 1: Look for conclusion patterns first (most reliable)
        conclusion_patterns = [
            r"Therefore,?\s*(?:x\s*=\s*|(?:the\s+)?(?:derivative|answer|solution)\s+is\s*)([^.,!?\s]+(?:\s*[+\-*/^]\s*[^.,!?\s]+)*)",
            r"So,?\s*(?:x\s*=\s*|(?:the\s+)?(?:derivative|answer|solution)\s+is\s*)([^.,!?\s]+(?:\s*[+\-*/^]\s*[^.,!?\s]+)*)",
            r"Thus,?\s*(?:x\s*=\s*|(?:the\s+)?(?:derivative|answer|solution)\s+is\s*)([^.,!?\s]+(?:\s*[+\-*/^]\s*[^.,!?\s]+)*)",
            r"Hence,?\s*(?:x\s*=\s*|(?:the\s+)?(?:derivative|answer|solution)\s+is\s*)([^.,!?\s]+(?:\s*[+\-*/^]\s*[^.,!?\s]+)*)",
        ]
        
        for pattern in conclusion_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                answer = matches[-1].strip()
                # Additional cleaning: if the answer contains words like "is the solution", extract just the mathematical part
                if re.search(r'\bis\s+the\s+solution\b', answer, re.IGNORECASE):
                    # Extract just the number or expression before "is the solution"
                    math_part = re.match(r'^([^a-df-hj-zA-DF-HJ-Z]*[0-9x+\-*/^]+[^a-df-hj-zA-DF-HJ-Z]*)', answer)
                    if math_part:
                        answer = math_part.group(1).strip()
                
                # Clean up common trailing punctuation but preserve mathematical expressions
                answer = re.sub(r'[.!?]+$', '', answer).strip()
                if answer:
                    return answer
        
        # Method 2: Look for variable assignments or mathematical expressions
        lines = response.strip().split('\n')
        
        # Check last few lines for mathematical expressions or assignments
        for line in reversed(lines[-5:]):  # Only check last 5 lines
            line = line.strip()
            # Match patterns like "x = 4" or "derivative is 2x + 3"
            expr_patterns = [
                r'^([a-zA-Z])\s*=\s*([^.!?\n]+)',  # Variable assignment - capture both var and value
                r'(?:derivative|answer|result|solution)\s+is\s+([^.,!?\s]+(?:\s*[+\-*/^]\s*[^.,!?\s]+)*)',  # Expression after "is"
            ]
            
            for pattern in expr_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    # For variable assignment, take the value part; for "is" patterns, take the expression
                    if pattern.startswith(r'^([a-zA-Z])'):  # Variable assignment
                        answer = match.group(2).strip()
                    else:  # "is" pattern
                        answer = match.group(1).strip()
                    
                    answer = re.sub(r'[.!?]+$', '', answer).strip()
                    if answer:
                        return answer
        
        # Method 3: Look for lines containing keywords, extract full expressions
        for line in reversed(lines):
            line_orig = line.strip()
            line_lower = line.strip().lower()
            if any(keyword in line_lower for keyword in ['therefore', 'so the answer', 'final answer', 'solution is', 'derivative is']):
                # Look for content after common separators, but be more precise
                for sep in ['is', ':', '=']:
                    if sep in line_lower:
                        parts = line_orig.split(sep)
                        if len(parts) > 1:
                            answer = parts[-1].strip()
                            
                            # If answer contains extra text like "is the solution to...", clean it
                            # Extract just the mathematical part at the beginning
                            math_match = re.match(r'^([^a-df-hj-zA-DF-HJ-Z]*[0-9x+\-*/^]+[^a-df-hj-zA-DF-HJ-Z]*)', answer)
                            if math_match:
                                answer = math_match.group(1).strip()
                            else:
                                # If no clear math pattern, take just the first few words
                                words = answer.split()
                                if len(words) > 3:  # If too many words, likely contains extra text
                                    answer = ' '.join(words[:3])  # Take first 3 words max
                            
                            answer = re.sub(r'[.!?]+$', '', answer).strip()
                            if answer:  # Make sure we got something
                                return answer
        
        # Method 4: Look for traditional keyword patterns but extract full expressions
        for line in reversed(lines):
            line_orig = line.strip()
            line_lower = line.strip().lower()
            if any(keyword in line_lower for keyword in ['answer', 'final', 'result']):
                # Extract expression after common separators, with better precision
                for sep in [':', '=', 'is']:
                    if sep in line_lower:
                        parts = line_orig.split(sep)
                        if len(parts) > 1:
                            answer = parts[-1].strip()
                            
                            # Clean up answers that contain extra explanatory text
                            # Extract just the mathematical part at the beginning
                            math_match = re.match(r'^([^a-df-hj-zA-DF-HJ-Z]*[0-9x+\-*/^]+[^a-df-hj-zA-DF-HJ-Z]*)', answer)
                            if math_match:
                                answer = math_match.group(1).strip()
                            else:
                                # For simple numeric answers, take just the first word if it contains digits
                                words = answer.split()
                                if words and any(c.isdigit() for c in words[0]):
                                    answer = words[0]
                            
                            answer = re.sub(r'[.!?]+$', '', answer).strip()
                            if answer:
                                return answer
        
        # Method 5: Find the last mathematical expression
        # Look for assignments or expressions that might be answers
        response_lines = response.strip().split('\n')
        for line in reversed(response_lines):
            line = line.strip()
            # Skip lines that look like they contain the original equation or intermediate steps
            if any(phrase in line.lower() for phrase in ['equation', 'given', 'solve for', 'we have', 'using', 'rule:']):
                continue
                
            # Look for lines that contain mathematical expressions or assignments
            if re.search(r'[a-zA-Z]\s*=\s*[^=]+', line) or any(word in line.lower() for word in ['derivative', 'answer', 'result']):
                # Try to extract the expression after = or "is"
                for sep in ['=', 'is']:
                    if sep in line.lower():
                        parts = line.split(sep)
                        if len(parts) > 1:
                            answer = parts[-1].strip()
                            
                            # Clean up extra explanatory text
                            math_match = re.match(r'^([^a-df-hj-zA-DF-HJ-Z]*[0-9x+\-*/^]+[^a-df-hj-zA-DF-HJ-Z]*)', answer)
                            if math_match:
                                answer = math_match.group(1).strip()
                            
                            answer = re.sub(r'[.!?]+$', '', answer).strip()
                            if answer and len(answer) > 0:
                                return answer
        
        # Method 6: Look for mathematical expressions in the latter half of the response
        words = response.split()
        total_words = len(words)
        
        # Look in the last portion of the text for complete mathematical expressions
        # Find sentences or phrases that might contain the answer
        sentences = re.split(r'[.!?]+', response)
        
        # Check the last few sentences for mathematical expressions
        for sentence in reversed(sentences[-3:]):  # Last 3 sentences
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Look for expressions like "2x + 3", "derivative is 2x + 3", etc.
            if any(keyword in sentence.lower() for keyword in ['derivative', 'answer', 'result', 'is']) or \
               re.search(r'[a-zA-Z][+\-*/^]\s*\d+|[+-]?\d*[a-zA-Z]', sentence):
                
                # Try to extract the mathematical part
                for sep in ['is', '=', ':']:
                    if sep in sentence.lower():
                        parts = sentence.split(sep)
                        if len(parts) > 1:
                            answer = parts[-1].strip()
                            if answer and len(answer) > 0:
                                return answer
                
                # If no separator, check if the whole sentence looks like an answer
                if re.search(r'[a-zA-Z][+\-*/^]\s*\d+|[+-]?\d*[a-zA-Z]', sentence):
                    return sentence
        
        # Final fallback: return the last word with digits (original behavior)
        for word in reversed(words):
            if any(char.isdigit() for char in word):
                return re.sub(r'[^\d+\-.]', '', word)
        
        # Last resort: return last word
        return words[-1] if words else ""<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

This project evaluates the quality of explanations generated by AI models. It includes a Python backend (Flask or FastAPI) and a minimal web frontend. Focus on code clarity, testability, and modularity.
