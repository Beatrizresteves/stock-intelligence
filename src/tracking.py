
from pathlib import Path
import argparse
import hashlib
import json
import os

import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.features import FEATURES
from src.training import create_models


MODEL_NAME = "stock-demand-7d"


def register_experiments(as_of):

    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://localhost:5000"
        )
    )

    mlflow.set_experiment("stock-intelligence")

    path = Path("outputs/models") / as_of

    metrics = pd.read_csv(path / "metrics.csv")

    with open(
        path / "champion.json",
        encoding="utf-8"
    ) as file:
        champion = json.load(file)

    best_name = champion["model"]

    # Registrar as metricas de validacao
    for _, row in metrics.iterrows():

        name = row["model"]

        with mlflow.start_run(run_name=name):

            mlflow.log_param("algorithm", name)
            mlflow.log_param("as_of", as_of)
            mlflow.log_param("horizon", 7)

            mlflow.log_params(
                create_models()[name].get_params()
            )

            mlflow.log_metrics({
                "mae": float(row["mae"]),
                "rmse": float(row["rmse"]),
                "wape": float(row["wape"])
            })

            mlflow.set_tag(
                "selected",
                str(name == best_name).lower()
            )

            mlflow.set_tag("stage", "validation")

            print(f"Experimento registrado: {name}")

    # Carregar o modelo campeao ja treinado
    model_path = path / "champion.joblib"

    model = joblib.load(model_path)

    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    client = MlflowClient()

    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}'"
    )

    matching = [
        v for v in versions
        if v.tags.get("model_hash") == model_hash
        and v.status == "READY"
    ]

    if matching:

        version = max(
            matching,
            key=lambda v: int(v.version)
        ).version

        print(f"Reutilizando versao: {version}")

    else:

        prediction_path = (
            Path("outputs/processed") / as_of
            / "prediction_features.csv"
        )

        sample = pd.read_csv(
            prediction_path
        )[FEATURES].head(5)

        signature = infer_signature(
            sample,
            model.predict(sample)
        )

        with mlflow.start_run(
            run_name="champion-refit"
        ):

            mlflow.log_params({
                "algorithm": best_name,
                "as_of": as_of
            })

            mlflow.log_metrics({
                f"test_{key}": value
                for key, value
                in champion["test_metrics"].items()
            })

            mlflow.set_tag(
                "stage", "champion_refit"
            )

            model_info = mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                signature=signature,
                input_example=sample
            )

            registered = mlflow.register_model(
                model_info.model_uri,
                MODEL_NAME,
                tags={"model_hash": model_hash}
            )

            version = registered.version

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        version
    )

    print(f"Modelo campeao: {best_name}")
    print(f"Versao registrada: {version}")
    print("Alias: champion")
    print("Registro concluido com sucesso!")

    return version


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--as-of", default="2026-12-14"
    )

    args = parser.parse_args()

    register_experiments(args.as_of)
