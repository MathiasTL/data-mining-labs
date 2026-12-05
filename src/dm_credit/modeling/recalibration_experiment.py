"""Experimento temporal sobre scores congelados; no reemplaza el calibrador oficial."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.special import expit, logit

from dm_credit.modeling import metrics as mt
from dm_credit.modeling.calibration import EPS, fit_calibrator
from dm_credit.modeling.pipeline import sha256_file


def fit_offset(y, scores):
    """Ajusta solo un intercepto en log-odds; conserva el orden de scores interiores."""
    rate = np.mean(y)
    if not 0 < rate < 1:
        raise ValueError("El bloque de ajuste debe contener ambas clases")
    margins = logit(np.clip(scores, EPS, 1 - EPS))
    return brentq(lambda offset: expit(margins + offset).mean() - rate, -50, 50)


def experiment(predictions):
    rows = []
    for start, end, val_start, val_end in [
        (60, 65, 66, 69),
        (66, 69, 70, 73),
        (66, 73, 74, 91),
    ]:
        fit = predictions.filter(pl.col("WEEK_NUM").is_between(start, end))
        expanding = predictions.filter(pl.col("WEEK_NUM").is_between(60, end))
        val = predictions.filter(pl.col("WEEK_NUM").is_between(val_start, val_end))
        for frame, first, last in (
            (fit, start, end),
            (expanding, 60, end),
            (val, val_start, val_end),
        ):
            if set(frame["WEEK_NUM"]) != set(range(first, last + 1)):
                raise ValueError(f"Faltan semanas del bloque {first}–{last}")
        y, p = val["target"].to_numpy(), val["raw_score"].to_numpy()
        offset = fit_offset(fit["target"].to_numpy(), fit["raw_score"].to_numpy())
        iso = fit_calibrator(expanding["target"], expanding["raw_score"])
        for name, q, fit_start, fit_end in (
            ("crudo", p, None, None),
            ("isotonica_acumulada", iso.predict(p), 60, end),
            (
                "intercepto_reciente",
                expit(logit(np.clip(p, EPS, 1 - EPS)) + offset),
                start,
                end,
            ),
        ):
            ratio = mt.calibration_ratio(y, q)
            ece, brier = mt.ece(y, q), mt.brier(y, q)
            base_brier = mt.brier(y, np.full(len(y), expanding["target"].mean()))
            rows.append(
                dict(
                    method=name,
                    fit_start=fit_start,
                    fit_end=fit_end,
                    eval_start=val_start,
                    eval_end=val_end,
                    oot_exploratory=val_start >= 74,
                    cases=len(y),
                    positives=int(y.sum()),
                    observed=float(y.mean()),
                    predicted=float(q.mean()),
                    ratio=ratio,
                    relative_error=abs(ratio - 1),
                    ece=ece,
                    brier=brier,
                    brier_reference=base_brier,
                    log_loss=mt.logloss(y, q),
                    auc=mt.auc(y, q),
                    offset=offset if name == "intercepto_reciente" else None,
                    passes=ece < 0.01 and abs(ratio - 1) < 0.20 and brier < base_brier,
                )
            )
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = experiment(pl.read_parquet(args.predictions))
    result.with_columns(
        pl.lit(sha256_file(args.predictions)).alias("predictions_sha256")
    ).write_csv(args.out)


if __name__ == "__main__":
    main()
