
import argparse

from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo

from prefect import flow, task
from prefect.runtime import task_run
from prefect.schedules import Cron

from src.ingestion import generate_source
from src.validation import validate_source
from src.features import process_features
from src.training import process_training
from src.tracking import register_experiments
from src.prediction import generate_predictions
from src.persistence import persist_forecasts


@task(
    name="Ingestao",
    retries=2,
    retry_delay_seconds=5,
    persist_result=False
)
def ingest_task(as_of, simulate_failure=False):

    if simulate_failure and task_run.run_count == 1:

        raise ConnectionError(
            "Falha transitoria simulada na ingestao"
        )

    generate_source(as_of)


@task(
    name="Validacao",
    persist_result=False
)
def validate_task(as_of):

    return validate_source(as_of)


@task(
    name="Feature Engineering",
    persist_result=False
)
def features_task(as_of, validated):

    process_features(as_of, validated)


@task(
    name="Treinamento",
    persist_result=False
)
def train_task(as_of):

    process_training(as_of)


@task(
    name="Registro MLflow",
    retries=2,
    retry_delay_seconds=10,
    persist_result=False
)
def register_task(as_of):

    return register_experiments(as_of)


@task(
    name="Previsao de Demanda",
    persist_result=False
)
def predict_task(as_of, version):

    generate_predictions(as_of, version)


@task(
    name="Persistencia SQLite",
    retries=2,
    retry_delay_seconds=5,
    persist_result=False
)
def persist_task(as_of):

    return persist_forecasts(as_of)


@flow(
    name="stock-intelligence",
    log_prints=True,
    persist_result=False
)
def stock_pipeline(
    as_of: str | None = None,
    simulate_failure: bool = False
):

    if as_of is None:

        as_of = (
            datetime.now(
                ZoneInfo("America/Sao_Paulo")
            ).date() - timedelta(days=1)
        ).isoformat()

    as_of = date.fromisoformat(as_of).isoformat()

    print(f"Iniciando pipeline: {as_of}")

    ingestion = ingest_task.submit(
        as_of, simulate_failure
    )

    validation = validate_task.submit(
        as_of,
        wait_for=[ingestion]
    )

    features = features_task.submit(
        as_of,
        validation
    )

    training = train_task.submit(
        as_of,
        wait_for=[features]
    )

    version = register_task.submit(
        as_of,
        wait_for=[training]
    )

    prediction = predict_task.submit(
        as_of,
        version
    )

    persistence = persist_task.submit(
        as_of,
        wait_for=[prediction]
    )

    return persistence.result()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--once",
        action="store_true"
    )

    parser.add_argument("--as-of")

    parser.add_argument(
        "--simulate-failure",
        action="store_true"
    )

    args = parser.parse_args()

    if args.once:

        stock_pipeline(
            args.as_of,
            args.simulate_failure
        )

    else:

        stock_pipeline.serve(
            name="daily",
            schedules=[
                Cron(
                    "0 7 * * *",
                    timezone="America/Sao_Paulo"
                )
            ],
            limit=1
        )
