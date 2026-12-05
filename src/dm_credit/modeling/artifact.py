"""Bundle portable LightGBM + vistas + isotónica, sin objetos pickle.

Los hashes detectan corrupción, no autentican un bundle de origen no confiable.
``raw_score`` es la probabilidad sin calibrar, no el margen log-odds.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from dm_credit.modeling import explain
from dm_credit.modeling.models import FittedModel
from dm_credit.modeling.pipeline import CONTROLS, transform_matrix
from dm_credit.preparation.views import FittedMatrixViews

_FILES = ("views.json", "model.txt", "calibration.json", "thresholds.json")


def _write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _probabilities(values, n):
    values = np.asarray(values, dtype=float)
    if (
        values.shape != (n,)
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise ValueError("probabilities must be finite and in [0, 1]")
    return values


def _calibration_state(calibrator):
    if (
        not isinstance(calibrator, IsotonicRegression)
        or calibrator.out_of_bounds != "clip"
    ):
        raise ValueError("calibrator must be a fitted IsotonicRegression with clipping")
    state = {
        "X_thresholds_": np.asarray(calibrator.X_thresholds_, dtype=float).tolist(),
        "y_thresholds_": np.asarray(calibrator.y_thresholds_, dtype=float).tolist(),
    }
    _restore_calibrator(state)
    return state


def _restore_calibrator(state):
    x = np.asarray(state["X_thresholds_"], dtype=float)
    y = np.asarray(state["y_thresholds_"], dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or (np.diff(x) <= 0).any():
        raise ValueError("invalid isotonic X_thresholds_")
    _probabilities(y, len(x))
    if (np.diff(y) < 0).any():
        raise ValueError("isotonic y_thresholds_ must be increasing")
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)


def _validate_model(fitted, views):
    names = list(views.predictor_columns("tree"))
    if (
        fitted.kind != "lightgbm"
        or fitted.view != "tree"
        or not isinstance(fitted.obj, lgb.Booster)
        or fitted.obj.params.get("objective") != "binary"
    ):
        raise ValueError("artifact requires a binary LightGBM tree model")
    if (
        fitted.names != names
        or fitted.obj.feature_name() != names
        or fitted.obj.num_feature() != len(names)
    ):
        raise ValueError("model feature names differ from fitted views")
    if set(names) & set(CONTROLS):
        raise ValueError("controls cannot be model features")


@dataclass
class ModelArtifact:
    fitted: FittedModel
    views: FittedMatrixViews
    calibrator: IsotonicRegression
    thresholds: object
    metadata: object

    def _matrix(self, frame):
        if not isinstance(frame, pl.DataFrame):
            raise TypeError("frame must be a polars DataFrame")
        required = set(self.views.spec.columns) | (
            set(self.views.control_columns) - {"target"}
        )
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        unknown = (
            set(frame.columns)
            - set(self.views.spec.columns)
            - set(self.views.dropped_features)
            - set(CONTROLS)
        )
        if unknown:
            raise ValueError(f"unknown input columns: {sorted(unknown)}")
        ids = frame["case_id"]
        if (
            ids.null_count()
            or ids.n_unique() != frame.height
            or (ids.dtype.is_float() and not ids.is_finite().all())
        ):
            raise ValueError("case_id must be unique, finite and non-null")
        frame = frame.drop("target") if "target" in frame.columns else frame
        X, names, _ = transform_matrix(self.views, frame, "tree", "test")
        if names != self.fitted.names:
            raise ValueError("input feature order differs from model")
        return X

    def _scores(self, X):
        raw = _probabilities(self.fitted.predict(X), len(X))
        calibrated = _probabilities(self.calibrator.predict(raw), len(X))
        return raw, calibrated

    def predict(self, frame) -> pl.DataFrame:
        """Predice en el orden recibido; no requiere ni utiliza target."""
        X = self._matrix(frame)
        if not len(X):
            return frame.select("case_id").with_columns(
                pl.lit(None, dtype=pl.Float64).alias("raw_score"),
                pl.lit(None, dtype=pl.Float64).alias("calibrated_score"),
            )
        raw, calibrated = self._scores(X)
        return pl.DataFrame(
            {
                "case_id": frame["case_id"],
                "raw_score": raw,
                "calibrated_score": calibrated,
            }
        )

    def explain(self, frame, n_cases=5) -> pl.DataFrame:
        """SHAP aditivo en log-odds y valores originales legibles (texto)."""
        X = self._matrix(frame)
        result = explain.local_shap(self.fitted, X, frame["case_id"], n_cases=n_cases)
        calibrated = _probabilities(
            self.calibrator.predict(result["raw_probability"].to_numpy()), result.height
        )
        selected = frame.filter(
            pl.col("case_id").is_in(result["case_id"].unique().implode())
        )
        # Una representación textual permite mezclar números y categorías sin perder etiquetas.
        originals = pl.concat(
            [
                selected.select(
                    "case_id",
                    pl.lit(name).alias("feature"),
                    pl.col(name).cast(pl.String).alias("original_feature_value"),
                )
                for name in self.fitted.names
            ]
        )
        return result.with_columns(
            pl.Series("calibrated_probability", calibrated)
        ).join(
            originals,
            on=["case_id", "feature"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )


def save_artifact(directory, fitted, views, calibrator, thresholds, metadata):
    """Publica un directorio nuevo mediante staging hermano; nunca sobrescribe."""
    directory = Path(directory)
    if os.path.lexists(directory):
        raise FileExistsError(directory)
    _validate_model(fitted, views)
    calibration = _calibration_state(calibrator)
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    try:
        _write_json(staging / "views.json", views.to_dict())
        fitted.obj.save_model(str(staging / "model.txt"))
        _write_json(staging / "calibration.json", calibration)
        _write_json(staging / "thresholds.json", thresholds)
        _write_json(
            staging / "manifest.json",
            {
                "version": 1,
                "metadata": metadata,
                "files": {name: _hash(staging / name) for name in _FILES},
            },
        )
        if os.path.lexists(directory):
            raise FileExistsError(directory)
        staging.rename(directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return directory


def load_artifact(directory):
    """Verifica todos los hashes antes de deserializar vistas, calibración o booster."""
    directory = Path(directory)
    manifest = _read_json(directory / "manifest.json")
    if manifest.get("version") != 1 or set(manifest.get("files", {})) != set(_FILES):
        raise ValueError("invalid artifact manifest version or files")
    if "metadata" not in manifest:
        raise ValueError("artifact manifest missing metadata")
    for name in _FILES:
        path = directory / name
        if (
            not path.is_file()
            or path.is_symlink()
            or _hash(path) != manifest["files"][name]
        ):
            raise ValueError(f"artifact hash verification failed: {name}")
    views = FittedMatrixViews.from_dict(_read_json(directory / "views.json"))
    booster = lgb.Booster(model_file=str(directory / "model.txt"))
    names = list(views.predictor_columns("tree"))
    cat_idx = [i for i, name in enumerate(names) if name in views.spec.categorical]
    fitted = FittedModel("lightgbm", booster, names, cat_idx, "tree")
    _validate_model(fitted, views)
    return ModelArtifact(
        fitted,
        views,
        _restore_calibrator(_read_json(directory / "calibration.json")),
        _read_json(directory / "thresholds.json"),
        manifest["metadata"],
    )
