"""OM2: SHAP global (TreeExplainer) con semilla fija y coeficientes estandarizados de la logística."""

from __future__ import annotations

import numpy as np
import polars as pl
import shap


def shap_importance(model, X: np.ndarray, *, n_sample: int = 20000, seed: int = 42) -> pl.DataFrame:
    """Media de |SHAP| por variable sobre una muestra de filas con semilla fija."""
    rng = np.random.default_rng(seed)
    if len(X) > n_sample:
        X = X[np.sort(rng.choice(len(X), n_sample, replace=False))]
    explainer = shap.TreeExplainer(model.obj)
    values = explainer.shap_values(X, check_additivity=False)
    if isinstance(values, list):  # versiones antiguas: una matriz por clase
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., -1]
    mean_abs = np.abs(values).mean(axis=0)
    out = pl.DataFrame({"feature": model.names, "mean_abs_shap": mean_abs}).sort(
        "mean_abs_shap", descending=True, maintain_order=True
    )
    return out.with_columns(rank=pl.int_range(1, out.height + 1))


def rank_change(val: pl.DataFrame, oot: pl.DataFrame) -> pl.DataFrame:
    """Cambio de rango (OOT menos P3 val): negativo = sube en importancia."""
    t = val.select("feature", pl.col("mean_abs_shap").alias("shap_val"), pl.col("rank").alias("rank_val")).join(
        oot.select("feature", pl.col("mean_abs_shap").alias("shap_oot"), pl.col("rank").alias("rank_oot")),
        on="feature",
        how="full",
        coalesce=True,
    )
    return t.with_columns(rank_change=pl.col("rank_oot") - pl.col("rank_val")).sort("rank_val")


def logistic_std_coefs(model, X_fit: np.ndarray) -> pl.DataFrame:
    """Coeficiente por desviación estándar de la columna en el bloque de ajuste (|coef * std|)."""
    coef = model.obj.coef_[0]
    std = X_fit.std(axis=0)
    out = pl.DataFrame({"feature": model.names, "coef": coef, "std_coef": coef * std})
    return out.sort(pl.col("std_coef").abs(), descending=True, maintain_order=True)


def local_shap(model, X, case_ids, *, n_cases=5) -> pl.DataFrame:
    """SHAP local binario en log-odds, sin target y con selección determinista.

    Selecciona posiciones redondeadas de ``linspace(0, n_rows - 1, k)``,
    con k=min(n_cases, n_rows), sobre el orden (raw_margin, case_id).
    Exporta todas las features y sus valores numéricos de la vista del modelo;
    los códigos categóricos no se decodifican. Verifica ambas identidades con
    rtol=1e-5 y atol=1e-7, sin transformar SHAP al espacio de probabilidades.
    """

    if (
        isinstance(n_cases, (bool, np.bool_))
        or not isinstance(n_cases, (int, np.integer))
        or n_cases < 1
    ):
        raise ValueError("n_cases debe ser un entero >= 1")
    X = np.asarray(X)
    ids = pl.Series("case_id", case_ids)
    names = list(model.names)
    if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
        raise ValueError("X debe ser una matriz 2D no vacía")
    if (
        X.shape[1] != len(names)
        or len(set(names)) != len(names)
        or not all(isinstance(n, str) and n for n in names)
    ):
        raise ValueError("X y feature names deben estar alineados y ser únicos")
    if ids.len() != X.shape[0] or ids.null_count() or ids.n_unique() != ids.len():
        raise ValueError("case_ids debe estar alineado con X, sin nulos ni duplicados")
    if ids.dtype.is_float() and ids.is_nan().any():
        raise ValueError("case_ids no puede contener NaN")
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError("X debe contener los códigos numéricos de la vista")
    if model.kind != "lightgbm" or model.obj.params.get("objective") != "binary":
        raise ValueError("local_shap requiere LightGBM binario")
    if model.obj.num_feature() != len(names) or model.obj.feature_name() != names:
        raise ValueError("feature names no coincide con el booster")

    margins = np.asarray(model.obj.predict(X, raw_score=True))
    if margins.shape != (len(X),) or not np.isfinite(margins).all():
        raise ValueError("raw_score binario inválido")
    order = (
        pl.DataFrame({"case_id": ids, "raw_margin": margins, "row": np.arange(len(X))})
        .sort(["raw_margin", "case_id"])["row"]
        .to_numpy()
    )
    quantiles = np.linspace(0, 1, min(n_cases, len(X)))
    selected = order[np.rint(quantiles * (len(X) - 1)).astype(int)]
    values = X[selected]
    explainer = shap.TreeExplainer(model.obj, model_output="raw")
    contributions = explainer.shap_values(values)
    if isinstance(contributions, list):
        contributions = (
            contributions[1] if len(contributions) == 2 else contributions[0]
        )
    contributions = np.asarray(contributions)
    if contributions.ndim == 3 and contributions.shape[-1] in (1, 2):
        contributions = contributions[..., -1]
    base = np.asarray(explainer.expected_value).reshape(-1)
    if contributions.shape != values.shape or base.size not in (1, 2):
        raise ValueError("Shape SHAP binario no soportado")
    base_value = float(base[-1])
    raw = margins[selected]
    probability = np.asarray(model.predict(values))
    sigmoid = np.exp(-np.logaddexp(0, -raw))
    if not np.allclose(
        base_value + contributions.sum(axis=1), raw, rtol=1e-5, atol=1e-7
    ):
        raise ValueError("SHAP no satisface aditividad con raw_score")
    if probability.shape != raw.shape or not np.allclose(
        sigmoid, probability, rtol=1e-5, atol=1e-7
    ):
        raise ValueError("sigmoid(raw_score) no coincide con predict")
    return pl.DataFrame(
        {
            "case_id": ids.gather(selected).repeat_by(len(names)).explode(),
            "selection_quantile": np.repeat(quantiles, len(names)),
            "feature": names * len(selected),
            "feature_value": values.reshape(-1),
            "shap_value": contributions.reshape(-1),
            "base_value": np.full(values.size, base_value),
            "raw_margin": np.repeat(raw, len(names)),
            "raw_probability": np.repeat(probability, len(names)),
            "output_space": ["raw_log_odds"] * values.size,
        }
    )


SHAP_SEEDS = (42, 43, 44, 45, 46)


def stability_summary(tables: list[pl.DataFrame], top_k: int = 20) -> dict:
    """Estabilidad del ranking SHAP entre muestras independientes (Chen et al., 2024).

    Spearman entre rankings completos y Jaccard del top-k, por pares de muestras; media y mínimo.
    ``per_feature`` trae el rango medio y su desviación (ddof=1) entre muestras.
    """
    feats = tables[0].sort("feature")["feature"].to_list()
    ranks = np.array([t.sort("feature")["rank"].to_numpy() for t in tables], float)
    tops = [set(t.sort("rank").head(top_k)["feature"].to_list()) for t in tables]
    rho, jac = [], []
    for i in range(len(tables)):
        for j in range(i + 1, len(tables)):
            d = ranks[i] - ranks[j]
            n = len(feats)
            rho.append(1 - 6 * float((d**2).sum()) / (n * (n**2 - 1)))
            jac.append(len(tops[i] & tops[j]) / len(tops[i] | tops[j]))
    std = ranks.std(axis=0, ddof=1) if len(tables) > 1 else np.zeros(len(feats))
    return {
        "n_samples": len(tables),
        "spearman_mean": float(np.mean(rho)) if rho else float("nan"),
        "spearman_min": float(np.min(rho)) if rho else float("nan"),
        "jaccard_mean": float(np.mean(jac)) if jac else float("nan"),
        "jaccard_min": float(np.min(jac)) if jac else float("nan"),
        "per_feature": pl.DataFrame({"feature": feats, "rank_mean": ranks.mean(axis=0), "rank_std": std}).sort("rank_mean"),
    }


def shap_stability(model, X: np.ndarray, *, seeds=SHAP_SEEDS, n_sample: int = 20000, top_k: int = 20) -> dict:
    """SHAP global en K muestras independientes (una semilla cada una) y su resumen de estabilidad."""
    tables = [shap_importance(model, X, n_sample=n_sample, seed=s) for s in seeds]
    summary = stability_summary(tables, top_k)
    summary["exhaustive"] = bool(len(X) <= n_sample)  # si la muestra es toda la población, no hay variación
    summary["n_rows"] = int(len(X))
    return {"summary": summary, "tables": tables}
