
from pathlib import Path
import argparse
import pandas as pd

from src.validation import validate_source


HORIZON = 7

FEATURES = [
    "lag_1",
    "lag_7",
    "mean_7",
    "mean_28",
    "std_28",
    "weekday",
    "month",
    "category_id",
    "price"
]


def build_features(products, sales, as_of):

    df = sales.merge(
        products,
        on="sku",
        how="inner",
        validate="many_to_one"
    )

    df = df.sort_values(
        ["sku", "day"]
    ).reset_index(drop=True)

    # Garantir que o histórico diário esteja completo
    expected_days = pd.date_range(
        "2025-01-01", as_of, freq="D"
    )

    if (
        not df["day"].isin(expected_days).all()
        or not df.groupby("sku")["day"].nunique()
        .eq(len(expected_days)).all()
        or set(df["sku"]) != set(products["sku"])
    ):
        raise ValueError("Historico diario incompleto")

    grouped = df.groupby("sku")["units"]

    # Informações conhecidas até o dia de referência
    df["lag_1"] = df["units"]

    df["lag_7"] = grouped.shift(6)

    df["mean_7"] = grouped.transform(
        lambda x: x.rolling(7).mean()
    )

    df["mean_28"] = grouped.transform(
        lambda x: x.rolling(28).mean()
    )

    df["std_28"] = grouped.transform(
        lambda x: x.rolling(28).std()
    )

    df["weekday"] = df["day"].dt.dayofweek

    df["month"] = df["day"].dt.month

    # Demanda acumulada nos próximos sete dias
    df["target"] = grouped.transform(
        lambda x: x.rolling(HORIZON)
        .sum().shift(-HORIZON)
    )

    # Remover linhas sem histórico suficiente
    df = df.dropna(subset=FEATURES)

    return df.reset_index(drop=True)


def process_features(as_of, validated=None):

    if validated is None:
        validated = validate_source(as_of)

    products, sales, inventory = validated

    features = build_features(products, sales, as_of)

    # Dados que possuem a resposta conhecida
    training = features.dropna(subset=["target"])

    # Dados atuais para previsão da demanda futura
    prediction = features[
        features["day"] == pd.Timestamp(as_of)
    ].copy()

    prediction = prediction.drop(columns=["target"])

    output = Path("outputs/processed") / as_of

    output.mkdir(parents=True, exist_ok=True)

    training.to_csv(
        output / "training_features.csv",
        index=False
    )

    prediction.to_csv(
        output / "prediction_features.csv",
        index=False
    )

    print("Feature engineering concluido!")
    print(f"Total de features: {len(features)}")
    print(f"Registros para treino: {len(training)}")
    print(f"Registros para previsao: {len(prediction)}")

    return training, prediction


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--as-of", default="2026-12-14"
    )

    args = parser.parse_args()

    process_features(args.as_of)
