from llm_interface import LLMInterface


class ModelSelector:
    """
    Selects forecasting model using LLM.
    """

    def __init__(self):
        self.llm = LLMInterface()

    def select(self, prompt: str):
        """
        Returns (model_type, explanation)
        """
        response = self.llm.query_model(prompt)

        model = response.get("model", "arima")
        reason = response.get("reason", "Default selection")

        # Safety: restrict outputs
        if model not in ["arima", "ets"]:
            model = "arima"
            reason = "Invalid model from LLM, fallback to ARIMA"

        return model, reason