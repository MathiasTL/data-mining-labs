"""Reconstruye y persiste LightGBM congelado; no selecciona ni modifica la corrida histórica."""

from __future__ import annotations

import argparse
import gc
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import lightgbm
import numpy as np
import polars as pl
import sklearn

from dm_credit.modeling import calibration as cb
from dm_credit.modeling import evaluation as ev
from dm_credit.modeling import explain as ex
from dm_credit.modeling import folds as fd
from dm_credit.modeling import inference
from dm_credit.modeling import metrics as mt
from dm_credit.modeling import models as md
from dm_credit.modeling import pipeline as pp
from dm_credit.modeling.artifact import load_artifact, save_artifact


def frozen_config(reference):
    reference = Path(reference)
    config = json.loads((reference / "config.json").read_text())
    cfg, patterns = inference.selected_model(reference)
    marker = json.loads((reference / "final.done").read_text())
    if config.get("sample_frac") is not None:
        raise ValueError(
            "La reconstrucción requiere una corrida histórica sin muestreo"
        )

    return cfg, config, marker, patterns


def export_selected(matrix_dir, reference, artifact_dir, report_dir):
    matrix_dir, reference = Path(matrix_dir), Path(reference)
    artifact_dir, report_dir = Path(artifact_dir), Path(report_dir)
    if artifact_dir.exists() or (report_dir / "export_started.json").exists():
        raise FileExistsError(
            "Se requiere un artefacto y un registro de exportación nuevos"
        )
    cfg, historical, marker, patterns = frozen_config(reference)
    expected = marker["matrix_sha256"]
    for split in ("train", "oot"):
        actual = pp.sha256_file(matrix_dir / f"feature_matrix__{split}.parquet")
        if actual != expected[split]:
            raise ValueError(f"Matriz {split} distinta de la corrida congelada")
    report_dir.mkdir(parents=True, exist_ok=True)
    audit = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        purpose="Reconstrucción explicativa posterior; sin selección ni cambios con OOT",
        reference=str(reference),
        config_id=cfg.config_id,
        matrix_sha256=expected,
        selection_sha256=marker["selection_sha256"],
        versions=dict(
            python=platform.python_version(),
            lightgbm=lightgbm.__version__,
            sklearn=sklearn.__version__,
            polars=pl.__version__,
        ),
        historical_versions=historical["versions"],
    )
    (report_dir / "export_started.json").write_text(json.dumps(audit, indent=2) + "\n")
    matrix = pp.load_matrix(matrix_dir)
    dev, spec, excluded = pp.exclude_columns(matrix.train, matrix.spec, patterns)
    ctx = pp.prepare_fold(dev, spec, fd.get_fold("P3"))
    md.set_n_jobs(historical.get("n_jobs", 8))
    print("Entrenando configuración congelada, semanas 0–59", flush=True)
    preds, fitted = md.fit_predict(cfg, ctx, ["val"], return_model=True)
    calibrator = cb.fit_calibrator(ctx.y_val, preds["val"])
    thresholds = ev.fit_thresholds(ctx.y_val, preds["val"])
    audit.update(
        excluded_columns=list(excluded),
        fit_weeks=[0, 59],
        calibration_weeks=[60, 73],
        calibration_warning="La corrida histórica no cumple calibración OOT; no usar como PD operativa",
    )
    save_artifact(artifact_dir, fitted, ctx.views, calibrator, thresholds, audit)
    loaded = load_artifact(artifact_dir)
    val = loaded.predict(ctx.raw["val"].drop("target"))
    if not np.allclose(val["raw_score"].to_numpy(), preds["val"], rtol=0, atol=1e-12):
        raise ValueError("Predicciones diferentes después de cargar el bundle")
    if not np.allclose(
        val["calibrated_score"].to_numpy(),
        calibrator.predict(preds["val"]),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Calibración diferente después de cargar el bundle")
    del fitted, val, preds
    gc.collect()

    # Nueva lectura explicativa del OOT conocido: registrar antes de deserializar sus filas.
    (report_dir / "oot_explanatory_read.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    oot, _ = pp.load_oot(matrix_dir)
    oot = pp.align_oot(oot, dev)
    periods = {"P3_fit": ctx.raw["fit"], "P3_val": ctx.raw["val"], "OOT": oot}
    local, global_rank, comparisons = [], {}, []
    metric_rows, prediction_frames = [], []
    historical_metrics = pl.read_csv(reference / "oot_metrics.csv")
    fidelity = []
    for period, frame in periods.items():
        print(f"Explicando {period}", flush=True)
        table = loaded.explain(frame, n_cases=5).join(
            frame.select("case_id", "WEEK_NUM", "target"),
            on="case_id",
            how="left",
            validate="m:1",
        )
        table = table.with_columns(
            pl.lit(period).alias("period"),
            pl.lit(period == "P3_fit").alias("model_in_sample"),
        )
        local.append(table)
        X = loaded._matrix(frame)
        global_rank[period] = ex.shap_importance(
            loaded.fitted, X, n_sample=20000, seed=42
        )
        del X
        if period == "P3_fit":
            continue
        prediction = loaded.predict(frame)
        p, q = (
            prediction["raw_score"].to_numpy(),
            prediction["calibrated_score"].to_numpy(),
        )
        y, weeks = frame["target"].to_numpy(), frame["WEEK_NUM"].to_numpy()
        raw = mt.summarize(y, p, weeks)
        calibrated = mt.summarize(y, q, weeks)
        values = {
            **raw,
            **{f"cal_{k}": calibrated[k] for k in ("brier", "logloss", "ece")},
            "cal_ratio": calibrated["calib_ratio"],
        }
        metric_rows.append(dict(period=period, **values))
        old = historical_metrics.filter(
            (pl.col("model") == "lightgbm")
            & (pl.col("variant") == "p3_model")
            & (pl.col("period") == period)
        ).row(0, named=True)
        for name in (
            "auc",
            "gini_stability",
            "brier",
            "logloss",
            "cal_brier",
            "cal_logloss",
            "cal_ece",
            "cal_ratio",
        ):
            delta = float(values[name] - old[name])
            fidelity.append(
                dict(
                    period=period,
                    metric=name,
                    historical=old[name],
                    reconstructed=values[name],
                    delta=delta,
                    matches_at_1e_8=bool(abs(delta) <= 1e-8),
                )
            )
        prediction_frames.append(
            prediction.with_columns(
                frame["WEEK_NUM"], frame["target"], pl.lit(period).alias("period")
            )
        )
    for period in ("P3_fit", "P3_val"):
        comparisons.append(
            ex.rank_change(global_rank[period], global_rank["OOT"])
            .rename(
                {
                    "shap_val": "shap_reference",
                    "rank_val": "rank_reference",
                }
            )
            .with_columns(
                pl.lit(period).alias("reference_period"),
                pl.lit("OOT").alias("comparison_period"),
            )
        )
    pl.concat(local).write_csv(report_dir / "shap_local.csv")
    pl.concat(
        [
            table.with_columns(pl.lit(period).alias("period"))
            for period, table in global_rank.items()
        ]
    ).write_csv(report_dir / "shap_rank.csv")
    pl.concat(comparisons).write_csv(report_dir / "shap_period_comparison.csv")
    pl.DataFrame(metric_rows).write_csv(report_dir / "metrics.csv")
    pl.DataFrame(fidelity).write_csv(report_dir / "historical_fidelity.csv")
    pl.concat(prediction_frames).write_parquet(report_dir / "predictions.parquet")
    test = pl.read_parquet(matrix_dir / "feature_matrix__test.parquet")
    test_predictions = loaded.predict(test)
    test_predictions.write_csv(report_dir / "test_predictions.csv")
    inference.submission_for(
        pl.read_csv(
            Path("data/sample_submission.csv"), schema_overrides={"case_id": pl.Int64}
        ),
        test_predictions.select(
            pl.col("case_id").cast(pl.Int64), pl.col("raw_score").alias("score")
        ),
    ).write_csv(report_dir / "submission.csv")
    audit.update(
        status="completed",
        artifact_dir=str(artifact_dir),
        local_cases_per_period=5,
        roundtrip_predictions_match=True,
        fidelity_all_metrics_match=all(r["matches_at_1e_8"] for r in fidelity),
        fidelity_limit="Comparación agregada; no prueba identidad histórica por caso sin predicciones originales",
        test_cases=test.height,
    )
    (report_dir / "export_completed.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    export_selected(args.matrix_dir, args.reference, args.artifact_dir, args.report_dir)


if __name__ == "__main__":
    main()
