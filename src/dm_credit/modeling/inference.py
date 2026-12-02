"""Regenera el LightGBM elegido y puntúa la matriz E5 de prueba del prototipo académico."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

from dm_credit import io
from dm_credit.modeling import folds, models, pipeline

MODEL = "lightgbm"
TEST_FILE = "feature_matrix__test.parquet"
SUBMISSION_COLUMNS = ["case_id", "score"]


def selected_model(run_dir: Path) -> tuple[models.ModelConfig, list[str]]:
    """Recupera los parámetros y exclusiones de la selección evaluada."""
    selection_path = run_dir / "selection.json"
    marker = json.loads((run_dir / "final.done").read_text())
    if marker["status"] != "completed" or marker["selection_sha256"] != pipeline.sha256_file(selection_path):
        raise ValueError("La selección debe corresponder a una evaluación final completada.")

    config_id = json.loads(selection_path.read_text())["selected"][MODEL]
    config = next((cfg for cfg in models.grid(MODEL) if cfg.config_id == config_id), None)
    if config is None:
        raise ValueError(f"Configuración de LightGBM desconocida: {config_id}")
    recorded = json.loads((run_dir / "config.json").read_text())
    groups = recorded["ablation_groups"]
    patterns = [pattern for group in marker["excluded_groups"][MODEL] for pattern in groups[group]]
    return config, patterns


def submission_for(template: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Valida casos y puntajes y devuelve las filas en el orden de la plantilla."""
    if template.columns != SUBMISSION_COLUMNS:
        raise ValueError("La plantilla debe tener las columnas case_id y score, en ese orden.")
    for label, frame in (("plantilla", template), ("matriz de prueba", scores)):
        ids = frame["case_id"]
        if len(ids) == 0 or ids.null_count() or ids.n_unique() != len(ids):
            raise ValueError(f"Los case_id de {label} deben ser únicos, no nulos y no vacíos.")
    if set(template["case_id"]) != set(scores["case_id"]):
        raise ValueError("Los case_id de prueba y de la plantilla deben coincidir.")
    values = scores["score"]
    if values.null_count() or not (values.is_finite() & values.is_between(0, 1)).all():
        raise ValueError("Todos los puntajes deben ser finitos y estar entre 0 y 1.")
    return template.select("case_id").join(scores, on="case_id", maintain_order="left", validate="1:1")


def predict_test(matrix_dir: Path, run_dir: Path, template: pl.DataFrame) -> pl.DataFrame:
    cfg, patterns = selected_model(run_dir)
    matrix = pipeline.load_matrix(matrix_dir)
    train, spec, dropped = pipeline.exclude_columns(matrix.train, matrix.spec, patterns)
    test = pl.read_parquet(matrix_dir / TEST_FILE).drop(dropped, strict=False)
    del matrix

    ctx = pipeline.prepare_fold(train, spec, folds.get_fold("P3"))
    fitted = models.fit_model(cfg, ctx)
    features, names, categorical = pipeline.transform_matrix(ctx.views, test, fitted.view, "test")
    if names != fitted.names or categorical != fitted.cat_idx:
        raise ValueError("El esquema de inferencia difiere del esquema de ajuste.")
    scores = test.select(pl.col("case_id").cast(template.schema["case_id"])).with_columns(
        pl.Series("score", fitted.predict(features))
    )
    return submission_for(template, scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, default=io.data_dir() / "artifacts/preparation/E5-v2")
    parser.add_argument("--run-dir", type=Path, default=Path("results/modeling/v2-run1"))
    parser.add_argument("--sample-submission", type=Path, default=io.data_dir() / "sample_submission.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".csv" or args.out.resolve() == args.sample_submission.resolve():
        parser.error("--out debe ser un CSV distinto de la plantilla.")
    try:
        template = pl.read_csv(args.sample_submission, schema_overrides={"case_id": pl.Int64})
        if template.columns != SUBMISSION_COLUMNS:
            raise ValueError("La plantilla debe tener las columnas case_id y score, en ese orden.")
        submission = predict_test(args.matrix_dir, args.run_dir, template)
    except (OSError, ValueError, KeyError, pl.exceptions.PolarsError) as exc:
        parser.error(str(exc))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, suffix=".csv", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        submission.write_csv(temp_path)
        temp_path.replace(args.out)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{args.out}: {submission.height} casos con puntajes de LightGBM en [0, 1].")


if __name__ == "__main__":
    main()
