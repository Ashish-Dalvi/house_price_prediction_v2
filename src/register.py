# ---- Step 8: Register the best run and promote it only if it beats @champion ----
import os
 
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_squared_error
 
EXPERIMENT = "house_price_prediction_v2"
MODEL_NAME = "house-price-model"
TARGET = "median_house_value"
 
# The MLflow server; the Airflow DAG sets MLFLOW_TRACKING_URI to reach your laptop
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
client = MlflowClient()
 
# ---- Every model is compared on the same validation data ----
validation = pd.read_csv("data/processed/validation.csv")
X_val, y_val = validation.drop(columns=[TARGET]), validation[TARGET]
 
 
def val_rmse(model_uri):
    # Load a model and score it on the validation data
    model = mlflow.pyfunc.load_model(model_uri)
    return np.sqrt(mean_squared_error(y_val, model.predict(X_val)))
 
 
# ---- The best run of the experiment: lowest validation RMSE ----
best = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    order_by=["metrics.val_rmse ASC"],
    max_results=1,
).iloc[0]
best_run = client.get_run(best["run_id"])
model_id = best_run.outputs.model_outputs[0].model_id
new_rmse = val_rmse(f"models:/{model_id}")
print(f"Best run: {best_run.info.run_name}  val RMSE: {new_rmse:,.0f}")
 
# ---- Is there a champion already? ----
try:
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
except MlflowException:
    champion = None
 
if champion is None:
    # First time: the best run becomes version 1 and @champion
    version = mlflow.register_model(f"models:/{model_id}", MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"No champion yet: registered version {version} as @champion")
else:
    champion_rmse = val_rmse(f"models:/{MODEL_NAME}@champion")
    print(f"@champion is version {champion.version}  val RMSE: {champion_rmse:,.0f}")
    if new_rmse < champion_rmse:
        # Better: register it, move @champion to it, keep the old one as @previous
        version = mlflow.register_model(f"models:/{model_id}", MODEL_NAME).version
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        client.set_registered_model_alias(MODEL_NAME, "previous", champion.version)
        print(f"Promoted version {version} to @champion (version {champion.version} is now @previous)")
    else:
        print("Champion stays: the best new run is not better")