
from contextlib import closing
from datetime import date
from typing import Literal
import sqlite3
import os

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from mlflow import MlflowClient

from src.persistence import DATABASE
from src.features import FEATURES
from src.tracking import MODEL_NAME


app = FastAPI(
    title="Stock Intelligence API",
    description="Previsao de demanda e risco de ruptura",
    version="1.0.0"
)


def connect_database():

    if not DATABASE.exists():
        raise HTTPException(
            status_code=404,
            detail="Execute o pipeline primeiro"
        )

    conn = sqlite3.connect(
        f"file:{DATABASE.resolve().as_posix()}?mode=ro",
        uri=True
    )

    conn.row_factory = sqlite3.Row

    return conn


def resolve_date(conn, as_of):

    if as_of is not None:
        return as_of.isoformat()

    return conn.execute(
        "SELECT MAX(as_of) FROM forecasts"
    ).fetchone()[0]


@app.get("/health")
def health():

    return {"status": "ok"}


@app.get("/summary")
def summary(as_of: date | None = None):

    with closing(connect_database()) as conn:

        selected_date = resolve_date(conn, as_of)

        rows = conn.execute(
            """
            SELECT risk, COUNT(*) AS quantity
            FROM forecasts
            WHERE as_of = ?
            GROUP BY risk
            """,
            (selected_date,)
        ).fetchall()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail="Nenhuma previsao encontrada"
        )

    risks = {
        row["risk"]: row["quantity"]
        for row in rows
    }

    return {
        "as_of": selected_date,
        "total_products": sum(risks.values()),
        "high_risk": risks.get("ALTO", 0),
        "attention": risks.get("ATENCAO", 0),
        "low_risk": risks.get("BAIXO", 0)
    }


@app.get("/forecasts")
def forecasts(
    as_of: date | None = None,
    risk: Literal[
        "ALTO", "ATENCAO", "BAIXO"
    ] | None = None,
    limit: int = Query(60, ge=1, le=500)
):

    with closing(connect_database()) as conn:

        selected_date = resolve_date(conn, as_of)

        rows = conn.execute(
            """
            SELECT *
            FROM forecasts
            WHERE as_of = ?
            AND (? IS NULL OR risk = ?)
            ORDER BY suggested_order DESC, sku
            LIMIT ?
            """,
            (selected_date, risk, risk, limit)
        ).fetchall()

    return {
        "as_of": selected_date,
        "count": len(rows),
        "items": [dict(row) for row in rows]
    }


class PredictionInput(BaseModel):

    lag_1: float = Field(ge=0)
    lag_7: float = Field(ge=0)
    mean_7: float = Field(ge=0)
    mean_28: float = Field(ge=0)
    std_28: float = Field(ge=0)
    weekday: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    category_id: int = Field(ge=0, le=4)
    price: float = Field(gt=0)


@app.post("/predict")
def predict(data: PredictionInput):

    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://localhost:5000"
        )
    )

    try:

        client = MlflowClient()

        version = client.get_model_version_by_alias(
            MODEL_NAME, "champion"
        ).version

        model = mlflow.sklearn.load_model(
            f"models:/{MODEL_NAME}/{version}"
        )

        features = pd.DataFrame(
            [data.model_dump()],
            columns=FEATURES
        )

        demand = model.predict(features)[0]

        return {
            "demand_7d": int(
                np.ceil(max(float(demand), 0))
            ),
            "model_version": version
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail="Modelo indisponivel"
        ) from error
