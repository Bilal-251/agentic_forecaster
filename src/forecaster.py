import pandas as pd

from sktime.forecasting.arima import AutoARIMA
from sktime.forecasting.exp_smoothing import ExponentialSmoothing

from model_selector import ModelSelector


class AgenticForecaster:
    """
    End-to-end agentic forecasting pipeline.
    """

    def __init__(self):
        self.selector = ModelSelector()

    def _get_model(self, model_type: str):
        if model_type == "ets":
            return ExponentialSmoothing()
        return AutoARIMA()

    def forecast(self, y: pd.Series, prompt: str, horizon: int = 12):
        """
        Runs full pipeline:
        Prompt → LLM → Model → Forecast
        """
        model_type, explanation = self.selector.select(prompt)

        model = self._get_model(model_type)

        model.fit(y)

        fh = list(range(1, horizon + 1))
        y_pred = model.predict(fh=fh)

        return {
            "model": model_type,
            "forecast": y_pred,
            "explanation": explanation
        }
    

if __name__ == "__main__":
    from sktime.datasets import load_airline

    y = load_airline()

    agent = AgenticForecaster()

    prompt = "The data shows strong yearly seasonality"

    result = agent.forecast(y, prompt)

    print("Model:", result["model"])
    print("Reason:", result["explanation"])
    print(result["forecast"])