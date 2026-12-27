import os

import pandas as pd
import requests
from flask import Flask, render_template_string, request

from src.features import OCEAN_CATEGORIES, add_features

app = Flask(__name__)
MODEL_URL = os.getenv("MODEL_URL", "http://127.0.0.1:8080/invocations")

# name, label, example value (order matches the training data)
FIELDS = [
    ("longitude", "Longitude", -122.23),
    ("latitude", "Latitude", 37.88),
    ("housing_median_age", "Median house age (years)", 41),
    ("total_rooms", "Total rooms in district", 880),
    ("total_bedrooms", "Total bedrooms in district", 129),
    ("population", "Population", 322),
    ("households", "Households", 126),
    ("median_income", "Median income (tens of thousands USD)", 8.3252),
]

PAGE = """
<!doctype html>
<title>House Price Prediction</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font-family: sans-serif; max-width: 420px; margin: 2rem auto; padding: 0 1rem; }
  label { display: block; margin-top: .8rem; }
  input, select, button { width: 100%; padding: .5rem; box-sizing: border-box; }
  button { margin-top: 1rem; }
</style>
<h1>House price prediction</h1>
<form method="post">
  {% for name, label, default in fields %}
    <label>{{ label }}
      <input type="number" step="any" name="{{ name }}" required
             value="{{ form.get(name, default) }}">
    </label>
  {% endfor %}
  <label>Ocean proximity
    <select name="ocean_proximity">
      {% for c in categories %}
        <option {% if c == form.get('ocean_proximity', 'NEAR BAY') %}selected{% endif %}>{{ c }}</option>
      {% endfor %}
    </select>
  </label>
  <button>Predict price</button>
</form>
{% if price is not none %}<h2>Predicted price: ${{ "{:,.0f}".format(price) }}</h2>{% endif %}
{% if error %}<p style="color:#b00">{{ error }}</p>{% endif %}
"""


@app.get("/healthz")
def healthz():
    return "ok"


@app.route("/", methods=["GET", "POST"])
def index():
    price, error, status = None, None, 200
    if request.method == "POST":
        try:
            row = {name: float(request.form[name]) for name, _, _ in FIELDS}
            if row["households"] <= 0 or row["population"] <= 0:
                raise ValueError("Households and population must be above 0")
            row["ocean_proximity"] = request.form["ocean_proximity"]
            features = add_features(pd.DataFrame([row]))
            payload = {"dataframe_split": features.to_dict(orient="split", index=False)}
            response = requests.post(MODEL_URL, json=payload, timeout=30)
            response.raise_for_status()
            price = response.json()["predictions"][0]
        except ValueError as e:
            error, status = f"Invalid input or response: {e}", 400
        except requests.RequestException as e:
            app.logger.error("Model request failed: %s", e)
            error, status = "Could not reach the model service. Check the predictor pod.", 502

    return render_template_string(
        PAGE, fields=FIELDS, categories=OCEAN_CATEGORIES,
        form=request.form, price=price, error=error,
    ), status