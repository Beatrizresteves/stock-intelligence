
import unittest
import sqlite3
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing

import pandas as pd

from src.validation import (
    validate_unique,
    validate_non_negative
)
from src.features import build_features
from src.prediction import classify_risk
from src.persistence import persist_forecasts


class TestPipeline(unittest.TestCase):

    def test_duplicate_validation(self):

        data = pd.DataFrame({
            "sku": ["SKU-001", "SKU-001"],
            "day": ["2026-12-14", "2026-12-14"]
        })

        with self.assertRaises(ValueError):

            validate_unique(
                data,
                ["sku", "day"],
                "Vendas"
            )

    def test_negative_validation(self):

        data = pd.DataFrame({
            "units": [10, -5, 20]
        })

        with self.assertRaises(ValueError):

            validate_non_negative(
                data,
                ["units"],
                "Vendas"
            )

    def test_feature_engineering(self):

        dates = pd.date_range(
            "2025-01-01",
            periods=40,
            freq="D"
        )

        products = pd.DataFrame({
            "sku": ["SKU-001"],
            "product": ["Piso"],
            "category_id": [0],
            "price": [100.0]
        })

        sales = pd.DataFrame({
            "sku": ["SKU-001"] * 40,
            "day": dates,
            "units": [2] * 40
        })

        features = build_features(
            products,
            sales,
            "2025-02-09"
        )

        self.assertEqual(len(features), 13)

        self.assertEqual(
            features.iloc[0]["mean_7"], 2
        )

        self.assertEqual(
            features.iloc[0]["target"], 14
        )

        self.assertTrue(
            pd.isna(features.iloc[-1]["target"])
        )

    def test_risk_classification(self):

        data = pd.DataFrame({
            "demand_7d": [70, 70, 70],
            "lead_days": [2, 2, 2],
            "stock": [5, 25, 40],
            "safety_stock": [10, 10, 10]
        })

        result = classify_risk(data)

        self.assertEqual(
            result["risk"].tolist(),
            ["ALTO", "ATENCAO", "BAIXO"]
        )

        self.assertEqual(
            result["suggested_order"].tolist(),
            [25, 5, 0]
        )

    def test_idempotence(self):

        original_directory = os.getcwd()

        with TemporaryDirectory() as directory:

            try:

                os.chdir(directory)

                as_of = "2026-12-14"

                forecast_path = (
                    Path("outputs/forecasts") / as_of
                )

                raw_path = (
                    Path("outputs/raw") / as_of
                )

                forecast_path.mkdir(
                    parents=True
                )

                raw_path.mkdir(
                    parents=True
                )

                data = pd.DataFrame([{
                    "as_of": as_of,
                    "sku": "SKU-001",
                    "product": "Piso",
                    "demand_7d": 70,
                    "stock": 5,
                    "lead_days": 2,
                    "safety_stock": 10,
                    "demand_lead": 20,
                    "projected_stock": -15,
                    "risk": "ALTO",
                    "suggested_order": 25,
                    "model_version": "1"
                }])

                data.to_csv(
                    forecast_path / "forecasts.csv",
                    index=False
                )

                pd.DataFrame({
                    "sku": ["SKU-001"]
                }).to_csv(
                    raw_path / "inventory.csv",
                    index=False
                )

                persist_forecasts(as_of)

                persist_forecasts(as_of)

                with closing(
                    sqlite3.connect("outputs/stock.db")
                ) as conn:

                    count = conn.execute(
                        "SELECT COUNT(*) FROM forecasts"
                    ).fetchone()[0]

                self.assertEqual(count, 1)

            finally:

                os.chdir(original_directory)


if __name__ == "__main__":

    unittest.main()
