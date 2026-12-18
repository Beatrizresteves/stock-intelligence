
from pathlib import Path
import argparse
import json

import pandas as pd
import numpy as np
import joblib

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from src.features import FEATURES, HORIZON


def split_data(data):

    last_day = data["day"].max()

    test_start = last_day - pd.Timedelta(days=27)

    validation_end = test_start - pd.Timedelta(
        days=HORIZON + 1
    )

    validation_start = validation_end - pd.Timedelta(
        days=27
    )

    train = data[
        data["day"] < validation_start
        - pd.Timedelta(days=HORIZON)
    ]

    validation = data[
        data["day"].between(
            validation_start,
            validation_end
        )
    ]

    test = data[
        data["day"] >= test_start
    ]

    if train.empty or validation.empty or test.empty:
        raise ValueError("Historico insuficiente")

    return train, validation, test


def create_models():

    return {
        "baseline": DummyRegressor(
            strategy="mean"
        ),

        "random_forest": RandomForestRegressor(
            n_estimators=60,
            max_depth=12,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=2
        ),

        "gradient_boosting": (
            HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=25,
                random_state=42
            )
        )
    }


def evaluate_model(y_real, y_pred):

    mae = mean_absolute_error(y_real, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_real, y_pred)
    )

    wape = (
        np.abs(y_real - y_pred).sum()
        / max(float(np.abs(y_real).sum()), 1)
    ) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "wape": float(wape)
    }


def train_models(data):

    train, validation, test = split_data(data)

    print(f"Treinamento: {len(train)} registros")
    print(f"Validacao: {len(validation)} registros")
    print(f"Teste: {len(test)} registros")

    X_train = train[FEATURES]
    y_train = train["target"]

    X_validation = validation[FEATURES]
    y_validation = validation["target"]

    models = create_models()

    results = []

    for name, model in models.items():

        print(f"\nTreinando: {name}")

        model.fit(X_train, y_train)

        predictions = np.maximum(
            model.predict(X_validation), 0
        )

        metrics = evaluate_model(
            y_validation,
            predictions
        )

        results.append({
            "model": name,
            **metrics
        })

        print(f"MAE: {metrics['mae']:.2f}")
        print(f"RMSE: {metrics['rmse']:.2f}")
        print(f"WAPE: {metrics['wape']:.2f}%")

    results = pd.DataFrame(results)

    results = results.sort_values(
        "mae"
    ).reset_index(drop=True)

    best_name = results.iloc[0]["model"]

    # Avaliar o campeao em dados independentes
    test_start = test["day"].min()

    pre_test = data[
        data["day"] < test_start
        - pd.Timedelta(days=HORIZON)
    ]

    best_model = create_models()[best_name]

    best_model.fit(
        pre_test[FEATURES],
        pre_test["target"]
    )

    test_predictions = np.maximum(
        best_model.predict(test[FEATURES]), 0
    )

    test_metrics = evaluate_model(
        test["target"],
        test_predictions
    )

    print(f"\nMelhor modelo: {best_name}")

    print("\nAvaliacao final no conjunto de teste:")
    print(f"MAE: {test_metrics['mae']:.2f}")
    print(f"RMSE: {test_metrics['rmse']:.2f}")
    print(f"WAPE: {test_metrics['wape']:.2f}%")

    # Retreinar para uso com todos os dados conhecidos
    best_model.fit(
        data[FEATURES],
        data["target"]
    )

    return results, best_name, best_model, test_metrics


def process_training(as_of):

    path = Path("outputs/processed") / as_of

    data = pd.read_csv(
        path / "training_features.csv",
        parse_dates=["day"]
    )

    results, name, model, test_metrics = train_models(
        data
    )

    output = Path("outputs/models") / as_of

    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "metrics.csv",
        index=False
    )

    joblib.dump(
        model,
        output / "champion.joblib"
    )

    with open(
        output / "champion.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump({
            "model": name,
            "test_metrics": test_metrics
        }, file, indent=4)

    print("\nTreinamento concluido com sucesso!")

    return results, name, model, test_metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--as-of",
        default="2026-12-14"
    )

    args = parser.parse_args()

    process_training(args.as_of)
