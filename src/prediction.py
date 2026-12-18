
from pathlib import Path
import argparse
import os

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient

from src.features import FEATURES, HORIZON
from src.tracking import MODEL_NAME


def classify_risk(df):

    df = df.copy()

    # Demanda estimada ate a reposicao
    df["demand_lead"] = np.ceil(
        df["demand_7d"] * df["lead_days"] / HORIZON
    ).astype(int)

    # Estoque disponivel ao final do prazo
    df["projected_stock"] = (
        df["stock"] - df["demand_lead"]
    )

    conditions = [
        df["projected_stock"] <= 0,
        df["projected_stock"] <= df["safety_stock"]
    ]

    classifications = [
        "ALTO",
        "ATENCAO"
    ]

    df["risk"] = np.select(
        conditions,
        classifications,
        default="BAIXO"
    )

    # Sugestao de quantidade para reposicao
    df["suggested_order"] = np.maximum(
        df["demand_lead"]
        + df["safety_stock"]
        - df["stock"],
        0
    ).astype(int)

    return df


def generate_predictions(as_of, version=None):

    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://localhost:5000"
        )
    )

    client = MlflowClient()

    # Identificar a versao campea
    if version is None:

        model_version = (
            client.get_model_version_by_alias(
                MODEL_NAME,
                "champion"
            )
        )

        version = model_version.version

    # Carregar o modelo registrado
    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{version}"
    )

    print(f"Versao do modelo: {version}")

    processed_path = (
        Path("outputs/processed") / as_of
    )

    raw_path = Path("outputs/raw") / as_of

    features = pd.read_csv(
        processed_path / "prediction_features.csv"
    )

    inventory = pd.read_csv(
        raw_path / "inventory.csv"
    )

    # Verificar integridade dos dados
    if features["sku"].duplicated().any():
        raise ValueError("SKUs duplicados nas features")

    if set(features["sku"]) != set(inventory["sku"]):
        raise ValueError("SKUs divergentes no estoque")

    if not inventory["lead_days"].between(1, HORIZON).all():
        raise ValueError("Prazo de reposicao invalido")

    if not features["day"].eq(as_of).all():
        raise ValueError("Data das features invalida")

    # Executar a previsao
    demand = model.predict(
        features[FEATURES]
    )

    features["demand_7d"] = np.ceil(
        np.maximum(demand, 0)
    ).astype(int)

    # Integrar previsoes com estoque
    result = features[
        ["sku", "product", "demand_7d"]
    ].merge(
        inventory,
        on="sku",
        validate="one_to_one"
    )

    result = classify_risk(result)

    result.insert(0, "as_of", as_of)
    result["model_version"] = version

    result = result.sort_values(
        "suggested_order",
        ascending=False
    )

    output = Path("outputs/forecasts") / as_of

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        output / "forecasts.csv",
        index=False
    )

    print("\nPrevisao concluida!")
    print(f"Produtos analisados: {len(result)}")

    print("\nDistribuicao dos riscos:")
    print(result["risk"].value_counts())

    print("\nTop 10 produtos para reposicao:")

    print(
        result[
            [
                "sku",
                "stock",
                "demand_7d",
                "risk",
                "suggested_order"
            ]
        ].head(10).to_string(index=False)
    )

    return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--as-of", default="2026-12-14"
    )

    args = parser.parse_args()

    generate_predictions(args.as_of)
