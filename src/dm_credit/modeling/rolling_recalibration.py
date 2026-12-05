"""Simulación retrospectiva semanal de recalibración; no publica un modelo operativo."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit

from dm_credit.modeling import metrics as mt
from dm_credit.modeling.calibration import EPS
from dm_credit.modeling.pipeline import sha256_file
from dm_credit.modeling.recalibration_experiment import fit_offset

WINDOW = 4
DELAYS = (0, 2, 4)


def simulate(frame):
    if set(frame["WEEK_NUM"]) != set(range(60, 92)):
        raise ValueError("Se requieren las semanas 60–91 de LightGBM P3")
    outputs = []
    for week in range(74, 92):
        current = frame.filter(pl.col("WEEK_NUM") == week)
        raw = current["raw_score"].to_numpy()
        for delay in DELAYS:
            end = week - 1 - delay
            start = end - WINDOW + 1
            fit = frame.filter(pl.col("WEEK_NUM").is_between(start, end))
            offset = fit_offset(fit["target"].to_numpy(), fit["raw_score"].to_numpy())
            candidates = [
                ("crudo", raw),
                ("isotonica_original", current["calibrated_score"].to_numpy()),
                ("intercepto_movil", expit(logit(np.clip(raw, EPS, 1 - EPS)) + offset)),
                ("tasa_constante", np.full(len(raw), fit["target"].mean())),
            ]
            for method, scores in candidates:
                outputs.append(
                    current.select("WEEK_NUM", "target").with_columns(
                        pl.lit(delay).alias("delay"),
                        pl.lit(method).alias("method"),
                        pl.lit(
                            start
                            if method in ("intercepto_movil", "tasa_constante")
                            else None
                        )
                        .cast(pl.Int64)
                        .alias("fit_start"),
                        pl.lit(
                            end
                            if method in ("intercepto_movil", "tasa_constante")
                            else None
                        )
                        .cast(pl.Int64)
                        .alias("fit_end"),
                        pl.Series("score", scores),
                    )
                )
    return pl.concat(outputs)


def summarize(predictions, keys):
    rows = []
    for key, block in predictions.group_by(keys, maintain_order=True):
        y, p = block["target"].to_numpy(), block["score"].to_numpy()
        ratio = mt.calibration_ratio(y, p)
        rows.append(
            dict(zip(keys, key))
            | dict(
                cases=len(y),
                observed=float(y.mean()),
                predicted=float(p.mean()),
                ece=mt.ece(y, p),
                relative_error=abs(ratio - 1),
                brier=mt.brier(y, p),
                log_loss=mt.logloss(y, p),
                auc=mt.auc(y, p),
            )
        )
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    predictions = simulate(pl.read_parquet(args.predictions))
    digest = pl.lit(sha256_file(args.predictions)).alias("predictions_sha256")
    for filename, keys in [
        ("rolling_summary.csv", ["delay", "method"]),
        ("rolling_weekly.csv", ["delay", "method", "WEEK_NUM", "fit_start", "fit_end"]),
    ]:
        summary = summarize(predictions, keys)
        join_keys = [
            key for key in keys if key not in ("method", "fit_start", "fit_end")
        ]
        baseline = summary.filter(pl.col("method") == "tasa_constante").select(
            *join_keys, pl.col("brier").alias("brier_reference")
        )
        summary.join(baseline, on=join_keys).with_columns(
            (
                (pl.col("ece") < 0.01)
                & (pl.col("relative_error") < 0.20)
                & (pl.col("brier") < pl.col("brier_reference"))
            ).alias("passes"),
            digest,
        ).sort(keys).write_csv(args.output_dir / filename)


if __name__ == "__main__":
    main()
