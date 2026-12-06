"""Ventana del calibrador elegida solo con semanas de desarrollo y aplicada una vez al OOT.

Corrección posterior a la evaluación v2: la isotónica oficial se ajustó con las
semanas 60–73 mezcladas y, medida en conjunto, cuadraba; por bloques ya
sobreestimaba tras la semana 66. Aquí la ventana se elige con un backtest que
solo ve semanas < 74, se congela y se aplica al OOT sin volver a elegir.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from dm_credit.modeling import metrics as mt
from dm_credit.modeling.artifact import load_artifact, save_artifact
from dm_credit.modeling.calibration import fit_calibrator
from dm_credit.modeling.pipeline import sha256_file

FIRST_WEEK = 60
CUTOFF = 74
WINDOWS = (4, 6, 8)
# Desde la 68 todas las ventanas candidatas caben completas en 60–73.
BACKTEST_WEEKS = range(FIRST_WEEK + max(WINDOWS), CUTOFF)
DIAGNOSTIC_BLOCKS = ((60, 73), (60, 63), (64, 65), (66, 73))


def _scores(frame, column):
    return frame["target"].to_numpy(), frame[column].to_numpy()


def _row(y, p, reference_rate):
    ratio = mt.calibration_ratio(y, p)
    brier = mt.brier(y, p)
    reference = mt.brier(y, [reference_rate] * len(y))
    return dict(
        cases=len(y),
        observed=float(y.mean()),
        predicted=float(p.mean()),
        ratio=ratio,
        relative_error=abs(ratio - 1),
        ece=mt.ece(y, p),
        brier=brier,
        brier_reference=reference,
        auc=mt.auc(y, p),
        passes=bool(mt.ece(y, p) < 0.01 and abs(ratio - 1) < 0.20 and brier < reference),
    )


def fit_window(frame, start, end):
    fit = frame.filter(pl.col("WEEK_NUM").is_between(start, end))
    if not fit.height:
        raise ValueError(f"sin casos para ajustar en semanas {start}–{end}")
    return fit_calibrator(*_scores(fit, "raw_score")), float(fit["target"].mean())


def select_window(dev):
    """Backtest semanal: para cada semana t se calibra con las n anteriores."""
    if dev["WEEK_NUM"].max() >= CUTOFF:
        raise ValueError("la selección solo puede usar semanas de desarrollo (< 74)")
    rows = []
    for n in WINDOWS:
        parts = []
        for week in BACKTEST_WEEKS:
            calibrator, _ = fit_window(dev, week - n, week - 1)
            current = dev.filter(pl.col("WEEK_NUM") == week)
            parts.append(
                current.with_columns(
                    pl.Series("score", calibrator.predict(current["raw_score"].to_numpy()))
                )
            )
        y, p = _scores(pl.concat(parts), "score")
        ratio = mt.calibration_ratio(y, p)
        rows.append(
            dict(window=n, relative_error=abs(ratio - 1), ratio=ratio, ece=mt.ece(y, p))
        )
    table = pl.DataFrame(rows)
    best = table.sort("relative_error", "ece").row(0, named=True)["window"]
    return best, table


def diagnose(dev):
    """Calibración oficial en desarrollo: conjunta y por bloques de semanas."""
    rows = []
    for start, end in DIAGNOSTIC_BLOCKS:
        y, p = _scores(dev.filter(pl.col("WEEK_NUM").is_between(start, end)), "calibrated_score")
        rows.append(dict(weeks=f"{start}-{end}", ratio=mt.calibration_ratio(y, p), ece=mt.ece(y, p)))
    return pl.DataFrame(rows)


def run(frame):
    if set(frame["WEEK_NUM"]) != set(range(FIRST_WEEK, 92)):
        raise ValueError("se requieren las predicciones congeladas de las semanas 60–91")
    dev = frame.filter(pl.col("WEEK_NUM") < CUTOFF)
    oot = frame.filter(pl.col("WEEK_NUM") >= CUTOFF)
    window, selection = select_window(dev)
    start = CUTOFF - window
    calibrator, window_rate = fit_window(dev, start, CUTOFF - 1)
    y = oot["target"].to_numpy()
    recalibrated = calibrator.predict(oot["raw_score"].to_numpy())
    official_rate = float(dev["target"].mean())
    comparison = pl.DataFrame(
        [
            dict(calibrator=f"isotonica_{FIRST_WEEK}_73_oficial")
            | _row(y, oot["calibrated_score"].to_numpy(), official_rate),
            dict(calibrator=f"isotonica_{start}_73") | _row(y, recalibrated, window_rate),
        ]
    )
    return dict(
        window=window,
        fit_weeks=[start, CUTOFF - 1],
        calibrator=calibrator,
        selection=selection,
        diagnostics=diagnose(dev),
        comparison=comparison,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="predictions.parquet de export_selected")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--artifact", type=Path, help="bundle v2 del que copiar modelo y vistas")
    parser.add_argument("--artifact-out", type=Path, help="bundle nuevo con el calibrador corregido")
    args = parser.parse_args()
    if bool(args.artifact) != bool(args.artifact_out):
        parser.error("--artifact y --artifact-out van juntos")
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} ya existe; elegir un directorio nuevo")

    result = run(pl.read_parquet(args.predictions))
    args.output_dir.mkdir(parents=True)
    result["selection"].write_csv(args.output_dir / "window_selection.csv")
    result["diagnostics"].write_csv(args.output_dir / "development_diagnostics.csv")
    result["comparison"].write_csv(args.output_dir / "oot_comparison.csv")
    manifest = dict(
        created_at_utc=datetime.now(UTC).isoformat(),
        purpose="Corrección posterior a la evaluación v2: ventana del calibrador elegida solo con desarrollo",
        predictions_sha256=sha256_file(args.predictions),
        windows_tested=list(WINDOWS),
        backtest_weeks=[min(BACKTEST_WEEKS), max(BACKTEST_WEEKS)],
        selected_window=result["window"],
        fit_weeks=result["fit_weeks"],
        oot_evaluations=1,
    )
    if args.artifact:
        base = load_artifact(args.artifact)
        metadata = base.metadata | dict(
            purpose=manifest["purpose"],
            calibration_fit_weeks=result["fit_weeks"],
            calibration_parent_sha256=sha256_file(args.artifact / "manifest.json"),
        )
        save_artifact(
            args.artifact_out, base.fitted, base.views, result["calibrator"], base.thresholds, metadata
        )
        manifest["artifact"] = str(args.artifact_out)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(result["comparison"])


if __name__ == "__main__":
    main()
