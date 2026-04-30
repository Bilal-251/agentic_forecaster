import os
import json
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv() 

class LLMInterface:
    """
    Handles interaction with Groq LLM for model selection.
    """

    def __init__(self, model="llama-3.1-8b-instant"):
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        self.model = model

    def query_model(self, prompt: str) -> dict:
        """
        Sends prompt to LLM and returns structured JSON response.
        """
        system_prompt = """
        You are a time series forecasting expert.

        Choose the best model:
        - "arima" → for trend-based data
        - "ets" → for seasonal data

        Respond ONLY in JSON:
        {
          "model": "arima or ets",
          "reason": "Give short explanation why selected one"
        }
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        content = response.choices[0].message.content

        try:
            return json.loads(content)
        except Exception:
            return {
                "model": "arima",
                "reason": "Fallback due to parsing error"
            }