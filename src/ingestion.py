
from pathlib import Path

import pandas as pd
import numpy as np


def generate_source(as_of):

    dates = pd.date_range(
        start="2025-01-01",
        end=as_of,
        freq="D"
    )

    products = []
    sales = []
    inventory = []

    categories = [
        "Piso vinilico",
        "Rodape",
        "Cola",
        "Papel de parede",
        "Acessorios"
    ]

    for i in range(1, 61):

        rng = np.random.default_rng(700 + i)

        sku = f"SKU-{i:04d}"
        category_id = (i - 1) % len(categories)
        category = categories[category_id]

        price = round(rng.uniform(15, 240), 2)
        base_demand = rng.uniform(2, 25)

        products.append({
            "sku": sku,
            "product": f"{category} {i}",
            "category_id": category_id,
            "price": price
        })

        weekly = 1 + 0.25 * np.sin(
            2 * np.pi * dates.dayofweek / 7
        )

        seasonal = 1 + 0.28 * np.cos(
            2 * np.pi * dates.dayofyear / 365.25
        )

        demand = rng.poisson(
            base_demand * weekly * seasonal
        )

        for day, units in zip(dates, demand):

            sales.append({
                "sku": sku,
                "day": day.strftime("%Y-%m-%d"),
                "units": units
            })

        inventory.append({
            "sku": sku,
            "stock": int(rng.integers(10, 300)),
            "lead_days": int(rng.integers(2, 8)),
            "safety_stock": int(
                np.ceil(np.mean(demand[-28:]) * 2)
            )
        })

    output = Path("outputs/raw") / as_of
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(products).to_csv(
        output / "products.csv", index=False
    )

    pd.DataFrame(sales).to_csv(
        output / "sales.csv", index=False
    )

    pd.DataFrame(inventory).to_csv(
        output / "inventory.csv", index=False
    )

    print(f"Produtos gerados: {len(products)}")
    print(f"Vendas geradas: {len(sales)}")
    print(f"Estoques gerados: {len(inventory)}")


if __name__ == "__main__":
    generate_source("2026-12-14")
