"""Contrato portable de inferencia y explicaciones, sin pickle."""

import json

import numpy as np
import polars as pl
import pytest
from modeling_fixtures import synthetic_matrix, synthetic_spec
from sklearn.isotonic import IsotonicRegression

from dm_credit.modeling import artifact as ar
from dm_credit.modeling import folds, models, pipeline
from dm_credit.modeling.calibration import fit_calibrator

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def trained():
    ctx = pipeline.prepare_fold(
        synthetic_matrix(per_week=12), synthetic_spec(), folds.get_fold("P1")
    )
    X, names, cat_idx = ctx.matrix("tree", "fit")
    import lightgbm as lgb

    booster = lgb.train(
        {
            "objective": "binary",
            "num_leaves": 5,
            "min_data_in_leaf": 8,
            "num_threads": 1,
            "verbosity": -1,
            "seed": 42,
            "deterministic": True,
        },
        lgb.Dataset(
            X, label=ctx.y_fit, feature_name=names, categorical_feature=cat_idx
        ),
        num_boost_round=12,
    )
    fitted = models.FittedModel("lightgbm", booster, names, cat_idx, "tree")
    val, _, _ = ctx.matrix("tree", "val")
    cal = fit_calibrator(ctx.y("val"), fitted.predict(val))
    return ctx, fitted, cal


@pytest.fixture
def bundle(tmp_path, trained):
    ctx, fitted, cal = trained
    path = ar.save_artifact(
        tmp_path / "bundle",
        fitted,
        ctx.views,
        cal,
        {"operating": 0.3},
        {"experiment": "synthetic"},
    )
    return path, ar.load_artifact(path)


def test_roundtrip_exact_and_unlabeled_context_parity(bundle, trained):
    path, loaded = bundle
    ctx, fitted, cal = trained
    frame = ctx.raw["val"].reverse()
    X, _, _ = ctx.matrix("tree", "val")
    expected = fitted.predict(X)[::-1]
    result = loaded.predict(frame.drop("target"))
    assert result.columns == ["case_id", "raw_score", "calibrated_score"]
    assert result["case_id"].equals(frame["case_id"])
    np.testing.assert_array_equal(result["raw_score"], expected)
    np.testing.assert_array_equal(result["calibrated_score"], cal.predict(expected))
    assert loaded.predict(frame).equals(result)
    assert loaded.views.to_dict() == ctx.views.to_dict()
    assert loaded.thresholds == {"operating": 0.3}
    assert loaded.metadata == {"experiment": "synthetic"}
    assert {p.name for p in path.iterdir()} == {*ar._FILES, "manifest.json"}
    assert loaded.predict(frame.head(0)).height == 0
    # Descartadas constantes son opcionales; jamás llegan a X.
    assert loaded.predict(frame.drop(list(ctx.views.dropped_features))).equals(result)


def test_clipping_knots_and_single_knot(tmp_path, trained):
    ctx, fitted, _ = trained
    for i, (x, y) in enumerate([([0.2, 0.4, 0.6], [0.1, 0.3, 0.9]), ([0.4], [0.3])]):
        cal = IsotonicRegression(out_of_bounds="clip").fit(x, y)
        path = ar.save_artifact(tmp_path / str(i), fitted, ctx.views, cal, {}, {})
        restored = ar.load_artifact(path).calibrator
        scores = np.array([-10, 0, 0.2, 0.3, 0.4, 0.5, 0.6, 1, 10])
        np.testing.assert_array_equal(restored.predict(scores), cal.predict(scores))


@pytest.mark.parametrize("name", ar._FILES)
def test_tampering_verified_before_loading(bundle, monkeypatch, name):
    path, _ = bundle
    (path / name).write_text("tampered")

    def forbidden(*args, **kwargs):
        pytest.fail("booster loaded before hash verification")

    monkeypatch.setattr(ar.lgb, "Booster", forbidden)
    with pytest.raises(ValueError, match="hash verification"):
        ar.load_artifact(path)


def test_overwrite_rejected_without_modifications(bundle, trained):
    path, _ = bundle
    ctx, fitted, cal = trained
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    with pytest.raises(FileExistsError):
        ar.save_artifact(path, fitted, ctx.views, cal, {}, {})
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}
    empty = path.parent / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        ar.save_artifact(empty, fitted, ctx.views, cal, {}, {})


def test_failed_save_cleans_staging(tmp_path, trained):
    ctx, fitted, cal = trained
    with pytest.raises(TypeError):
        ar.save_artifact(
            tmp_path / "bad", fitted, ctx.views, cal, {}, {"bad": object()}
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("column", ["x1", "cat", "case_id", "MONTH"])
def test_missing_input_field(bundle, trained, column):
    _, loaded = bundle
    with pytest.raises(ValueError, match="missing"):
        loaded.predict(trained[0].raw["val"].drop(column))


def test_unknown_feature_and_invalid_ids(bundle, trained):
    _, loaded = bundle
    frame = trained[0].raw["val"]
    with pytest.raises(ValueError, match="unknown"):
        loaded.predict(frame.with_columns(extra=pl.lit(1)))
    for ids in [pl.lit(1), pl.lit(None, dtype=pl.Int64), pl.lit(float("nan"))]:
        with pytest.raises(ValueError, match="case_id"):
            loaded.predict(frame.with_columns(ids.alias("case_id")))


def test_missing_bundle_file_and_manifest_field(bundle):
    path, _ = bundle
    manifest = json.loads((path / "manifest.json").read_text())
    del manifest["metadata"]
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata"):
        ar.load_artifact(path)
    manifest["metadata"] = {}
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "views.json").unlink()
    with pytest.raises(ValueError, match="hash verification"):
        ar.load_artifact(path)


def test_explanation_additivity_and_original_values(bundle, trained):
    _, loaded = bundle
    frame = (
        trained[0]
        .raw["val"]
        .drop("target")
        .with_columns(
            pl.when(pl.col("case_id") % 2 == 0)
            .then(pl.lit("unseen category"))
            .otherwise(pl.col("cat"))
            .alias("cat")
        )
    )
    result = loaded.explain(frame, n_cases=5)
    assert result["case_id"].n_unique() == 5
    summary = result.group_by("case_id").agg(
        pl.col("shap_value").sum(),
        pl.col("base_value").first(),
        pl.col("raw_margin").first(),
        pl.col("calibrated_probability").first(),
    )
    np.testing.assert_allclose(
        summary["shap_value"] + summary["base_value"],
        summary["raw_margin"],
        rtol=1e-5,
        atol=1e-7,
    )
    expected = summary.join(loaded.predict(frame), on="case_id")
    np.testing.assert_array_equal(
        expected["calibrated_probability"], expected["calibrated_score"]
    )
    original = result.filter(pl.col("feature") == "cat").join(
        frame.select("case_id", "cat"), on="case_id"
    )
    assert original["original_feature_value"].to_list() == original["cat"].to_list()


def test_explain_materializes_originals_only_for_selected_cases(
    bundle, trained, monkeypatch
):
    _, loaded = bundle
    frame = trained[0].raw["val"].drop("target")
    assert frame.height > 5
    expected = loaded.explain(frame, n_cases=5)
    original_concat = pl.concat
    observed = []

    def checked_concat(items, *args, **kwargs):
        items = list(items)
        if items and all("original_feature_value" in item.columns for item in items):
            observed.append([item.height for item in items])
            assert len(items) == len(loaded.fitted.names)
            for item in items:
                assert item.height == 5
                assert set(item["case_id"]) == set(expected["case_id"])
        return original_concat(items, *args, **kwargs)

    monkeypatch.setattr(ar.pl, "concat", checked_concat)
    result = loaded.explain(frame, n_cases=5)
    assert observed == [[5] * len(loaded.fitted.names)]
    assert result.equals(expected)
    assert loaded.fitted.obj.params["objective"] == "binary"


def test_nonfinite_probability_rejected(bundle, trained, monkeypatch):
    _, loaded = bundle
    frame = trained[0].raw["val"]
    for value in [np.nan, np.inf, -0.1, 1.1]:
        monkeypatch.setattr(
            loaded.fitted, "predict", lambda X, v=value: np.full(len(X), v)
        )
        with pytest.raises(ValueError, match="probabilities"):
            loaded.predict(frame)
