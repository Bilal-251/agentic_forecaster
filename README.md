# Agentic Forecaster using sktime

## Overview

This project presents a lightweight **agentic forecasting system** that integrates large language models (LLMs) with the `sktime` time series framework.

The system enables users to provide **natural language prompts**, which are interpreted by an LLM to dynamically select an appropriate forecasting model and generate predictions.

---

## Motivation

Selecting an appropriate forecasting model typically requires domain expertise. This project aims to lower that barrier by:

* Translating natural language into structured model decisions
* Automating model selection
* Providing interpretable reasoning for each decision

---

## Key Features

* LLM-driven model selection (via Groq)
* Integration with `sktime` forecasting models
* End-to-end pipeline:

  * Prompt → Decision → Model → Forecast
* Explanation generation for transparency
* Minimal and extensible design

---

## Architecture

```
User Prompt
    ↓
LLM (Groq)
    ↓
Model Selection (ARIMA / ETS)
    ↓
sktime Forecasting Model
    ↓
Predictions + Explanation
```

---

## Models Supported

* **ARIMA** → for trend-based data
* **Exponential Smoothing (ETS)** → for seasonal data

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/agentic-forecaster.git
cd agentic-forecaster
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install sktime pandas matplotlib groq python-dotenv
```

---

## Environment Setup

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_api_key_here
```

---

## How to Run

###  Option 1 — Run via Script (Recommended)

Navigate to the `src` directory:

```bash
cd src
python forecaster.py
```

Make sure `forecaster.py` contains a `main` block:

```python
if __name__ == "__main__":
    from sktime.datasets import load_airline

    y = load_airline()

    agent = AgenticForecaster()

    result = agent.forecast(
        y,
        prompt="The data shows strong yearly seasonality"
    )

    print("Model:", result["model"])
    print("Reason:", result["explanation"])
    print(result["forecast"])
```

---

###  Option 2 — Run in Jupyter Notebook

Open:

```
notebooks/demo.ipynb
```

Add path and run:

```python
import sys
sys.path.append("../src")

from forecaster import AgenticForecaster
from sktime.datasets import load_airline

y = load_airline()

agent = AgenticForecaster()

result = agent.forecast(y, "data has seasonality")

print(result)
```

---

## Example

**Input Prompt:**

```
"The data shows strong yearly seasonality"
```

**Output:**

```
Model: ets  
Reason: Seasonal patterns are best modeled using exponential smoothing  
Forecast: [values...]
```

---

## Project Structure

```
agentic-forecaster/
│
├── src/
│   ├── llm_interface.py
│   ├── model_selector.py
│   ├── forecaster.py
│
├── notebooks/
│   └── demo.ipynb
│
├── .env
├── README.md
```

---

## Future Work

* Add more forecasting models (Prophet, ML-based models)
* Integrate evaluation metrics (MAE, RMSE)
* Support CSV uploads
* Extend to multi-step agent workflows (MCP integration)

---

## Contribution

This project is developed as part of preparation for the European Summer of Code (ESoC) under the `sktime` ecosystem.

Contributions and suggestions are welcome.
