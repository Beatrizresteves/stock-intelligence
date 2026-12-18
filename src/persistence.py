
from pathlib import Path
from contextlib import closing
import argparse
import sqlite3

import pandas as pd


DATABASE = Path("outputs/stock.db")

COLUMNS = [
    "as_of",
    "sku",
    "product",
    "demand_7d",
    "stock",
    "lead_days",
    "safety_stock",
    "demand_lead",
    "projected_stock",
    "risk",
    "suggested_order",
    "model_version"
]


def create_table(conn):

    conn.execute("""
        CREATE TABLE IF NOT EXISTS forecasts (
            as_of TEXT NOT NULL,
            sku TEXT NOT NULL,
            product TEXT NOT NULL,
            demand_7d INTEGER NOT NULL,
            stock INTEGER NOT NULL,
            lead_days INTEGER NOT NULL,
            safety_stock INTEGER NOT NULL,
            demand_lead INTEGER NOT NULL,
            projected_stock INTEGER NOT NULL,
            risk TEXT NOT NULL,
            suggested_order INTEGER NOT NULL,
            model_version TEXT NOT NULL,

            PRIMARY KEY (as_of, sku)
        )
    """)


def persist_forecasts(as_of):

    path = (
        Path("outputs/forecasts") / as_of
        / "forecasts.csv"
    )

    df = pd.read_csv(
        path,
        dtype={"model_version": str}
    )

    if df.empty or df[COLUMNS].isna().any().any():
        raise ValueError("Previsoes vazias ou incompletas")

    if df.duplicated(["as_of", "sku"]).any():
        raise ValueError("Previsoes duplicadas")

    if not df["as_of"].eq(as_of).all():
        raise ValueError("Data de referencia invalida")

    inventory = pd.read_csv(
        Path("outputs/raw") / as_of / "inventory.csv"
    )

    if set(df["sku"]) != set(inventory["sku"]):
        raise ValueError("Previsoes com SKUs divergentes")

    DATABASE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with closing(sqlite3.connect(DATABASE)) as conn:

        create_table(conn)

        before = conn.execute(
            """
            SELECT COUNT(*)
            FROM forecasts
            WHERE as_of = ?
            """,
            (as_of,)
        ).fetchone()[0]

        # Inicio da transacao
        with conn:

            conn.execute(
                """
                DELETE FROM forecasts
                WHERE as_of = ?
                """,
                (as_of,)
            )

            conn.executemany(
                """
                INSERT INTO forecasts (
                    as_of,
                    sku,
                    product,
                    demand_7d,
                    stock,
                    lead_days,
                    safety_stock,
                    demand_lead,
                    projected_stock,
                    risk,
                    suggested_order,
                    model_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                df[COLUMNS].itertuples(
                    index=False,
                    name=None
                )
            )

        # Transacao confirmada
        after = conn.execute(
            """
            SELECT COUNT(*)
            FROM forecasts
            WHERE as_of = ?
            """,
            (as_of,)
        ).fetchone()[0]

        duplicates = conn.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT as_of, sku
                FROM forecasts
                GROUP BY as_of, sku
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]

        risks = conn.execute(
            """
            SELECT risk, COUNT(*)
            FROM forecasts
            WHERE as_of = ?
            GROUP BY risk
            """,
            (as_of,)
        ).fetchall()

        print("Persistencia concluida com sucesso!")
        print(f"Data de referencia: {as_of}")
        print(f"Registros anteriores: {before}")
        print(f"Registros posteriores: {after}")
        print(f"Registros duplicados: {duplicates}")

        print("\nDistribuicao dos riscos:")

        for risk, quantity in risks:
            print(f"{risk}: {quantity}")

    return {
        "as_of": as_of,
        "before": before,
        "after": after,
        "duplicates": duplicates
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--as-of", default="2026-12-14"
    )

    args = parser.parse_args()

    persist_forecasts(args.as_of)
