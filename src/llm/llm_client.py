"""
LLM Client for Ollama
"""
import requests
from typing import Optional


class OllamaClient:
    def __init__(
        self, 
        base_url: str = "http://localhost:11434", 
        model: str = "mistral:latest", 
        temperature: float = 0.1
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """
        Generate response from Ollama LLM
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "temperature": self.temperature,
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens
                    }
                },
                timeout=300  # 5 minutes timeout for combined search
            )
            response.raise_for_status()
            return response.json()["response"]
        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model is taking too long to respond. Try using Local or Global search instead, or consider using a faster model like TinyLlama."
        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to Ollama. Please ensure Ollama is running with 'ollama serve'."
        except Exception as e:
            return f"Error calling Ollama: {str(e)}"
    
    def is_available(self) -> bool:
        """
        Check if Ollama is running and accessible
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
