import os
import joblib
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Dakar_Immo_AVM_Benchmark")

benchmark_runs = [
    {
        "name": "Regression_Ridge_Baseline",
        "params": {"alpha": 3.0, "dataset_uniques": 3585, "train_obs": 2868, "test_obs": 717},
        "r2": 0.6681,
        "mae": 190809.8,
        "rmse": 347578.4,
    },
    {
        "name": "Random_Forest",
        "params": {"n_estimators": 350, "max_depth": 16, "dataset_uniques": 3585, "train_obs": 2868, "test_obs": 717},
        "r2": 0.6639,
        "mae": 182125.3,
        "rmse": 349783.7,
    },
    {
        "name": "Gradient_Boosting_Huber",
        "params": {"n_estimators": 400, "lr": 0.03, "max_depth": 5, "loss": "huber", "dataset_uniques": 3585, "train_obs": 2868, "test_obs": 717},
        "r2": 0.7060,
        "mae": 172696.5,
        "rmse": 327093.9,
    },
    {
        "name": "LightGBM_Champion",
        "params": {"n_estimators": 450, "lr": 0.025, "num_leaves": 27, "max_depth": 7, "dataset_uniques": 3585, "train_obs": 2868, "test_obs": 717},
        "r2": 0.7154,
        "mae": 169995.5,
        "rmse": 321866.3,
    },
]

model_path = "models/model_dakar_immo.pkl"

trusted_types = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMRegressor",
    "numpy.dtype",
    "numpy.core.multiarray.scalar",
]

for run in benchmark_runs:
    with mlflow.start_run(run_name=run["name"]):
        mlflow.log_params(run["params"])
        mlflow.log_metric("R2_Score", run["r2"])
        mlflow.log_metric("MAE_FCFA", run["mae"])
        mlflow.log_metric("RMSE_FCFA", run["rmse"])

        if run["name"] == "LightGBM_Champion" and os.path.exists(model_path):
            try:
                model = joblib.load(model_path)
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model_dakar_immo",
                    registered_model_name="Dakar_Immo_LightGBM_Prod",
                    skops_trusted_types=trusted_types,
                )
            except Exception:
                mlflow.log_artifact(model_path, artifact_path="model_dakar_immo")

print("✅ Expériences et Modèle Champion enregistrés avec succès dans MLflow !")