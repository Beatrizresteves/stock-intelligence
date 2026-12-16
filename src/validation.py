
from pathlib import Path
import argparse
import pandas as pd


def validate_columns(df, columns, name):

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: colunas ausentes: {missing}"
        )

    if df.empty:
        raise ValueError(f"{name}: arquivo vazio")

    if df[columns].isnull().any().any():
        raise ValueError(f"{name}: valores nulos")


def validate_unique(df, columns, name):

    if df.duplicated(subset=columns).any():
        raise ValueError(
            f"{name}: registros duplicados em {columns}"
        )


def validate_non_negative(df, columns, name):

    for column in columns:

        values = pd.to_numeric(
            df[column], errors="raise"
        )

        if (values < 0).any():
            raise ValueError(
                f"{name}: valor negativo em {column}"
            )


def validate_source(as_of, simulate_error=False):

    path = Path("outputs/raw") / as_of

    products = pd.read_csv(path / "products.csv")
    sales = pd.read_csv(path / "sales.csv")
    inventory = pd.read_csv(path / "inventory.csv")

    # Simulação de erro sem alterar o CSV original
    if simulate_error:
        sales = pd.concat(
            [sales, sales.iloc[[0]]],
            ignore_index=True
        )

    validate_columns(
        products,
        ["sku", "product", "category_id", "price"],
        "Produtos"
    )

    validate_columns(
        sales,
        ["sku", "day", "units"],
        "Vendas"
    )

    validate_columns(
        inventory,
        ["sku", "stock", "lead_days", "safety_stock"],
        "Estoque"
    )

    validate_unique(products, ["sku"], "Produtos")
    validate_unique(sales, ["sku", "day"], "Vendas")
    validate_unique(inventory, ["sku"], "Estoque")

    validate_non_negative(
        products, ["price"], "Produtos"
    )

    validate_non_negative(
        sales, ["units"], "Vendas"
    )

    validate_non_negative(
        inventory,
        ["stock", "lead_days", "safety_stock"],
        "Estoque"
    )

    valid_skus = set(products["sku"])

    if not set(sales["sku"]).issubset(valid_skus):
        raise ValueError("Vendas com SKU desconhecido")

    if set(inventory["sku"]) != valid_skus:
        raise ValueError("Estoque com SKUs divergentes")

    sales["day"] = pd.to_datetime(
        sales["day"],
        format="%Y-%m-%d",
        errors="raise"
    )

    if (sales["day"] > pd.Timestamp(as_of)).any():
        raise ValueError("Vendas com datas futuras")

    print("Validacao concluida com sucesso!")
    print(f"Produtos validados: {len(products)}")
    print(f"Vendas validadas: {len(sales)}")
    print(f"Estoques validados: {len(inventory)}")

    return products, sales, inventory


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--as-of", default="2026-12-14"
    )

    parser.add_argument(
        "--simulate-error", action="store_true"
    )

    args = parser.parse_args()

    validate_source(
        args.as_of, args.simulate_error
    )
