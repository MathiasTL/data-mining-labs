import json
from pathlib import Path

import polars as pl
import pytest

from dm_credit.modeling import inference, pipeline
from modeling_fixtures import synthetic_matrix, synthetic_spec

RUN = Path(__file__).resolve().parents[1] / "results/modeling/v2-run1"


def test_predict_test_regenerates_model_without_oot_and_keeps_template_order(tmp_path):
    spec = synthetic_spec()
    train = synthetic_matrix(per_week=30, weeks=(0, 73))
    test = train.head(4).drop("target").with_columns(pl.col("case_id") + 10_000)
    train.write_parquet(tmp_path / pipeline.TRAIN_FILE)
    test.write_parquet(tmp_path / inference.TEST_FILE)
    schema = [
        {"name": col, "logical_type": "float" if col in spec.numeric else "string"}
        for col in spec.columns
    ]
    manifest = tmp_path / "feature_matrix__train.manifest.json"
    manifest.write_text(json.dumps({"feature_schema": schema}))
    template = test.select("case_id").reverse().with_columns(score=pl.lit(0.5))

    output = inference.predict_test(tmp_path, RUN, template)

    assert output.columns == template.columns
    assert output["case_id"].equals(template["case_id"])
    assert output["score"].is_between(0, 1).all()
    assert output["score"].n_unique() > 1


@pytest.mark.parametrize(
    ("ids", "values", "message"),
    [
        ([1, 1], [0.3, 0.4], "únicos"),
        ([1, 3], [0.3, 0.4], "coincidir"),
        ([1, 2], [0.3, float("nan")], "finitos"),
        ([1, 2], [0.3, 1.01], "entre 0 y 1"),
    ],
)
def test_invalid_score_output_is_rejected(ids, values, message):
    template = pl.DataFrame({"case_id": [1, 2], "score": [0.5, 0.5]})
    scores = pl.DataFrame({"case_id": ids, "score": values})
    with pytest.raises(ValueError, match=message):
        inference.submission_for(template, scores)
