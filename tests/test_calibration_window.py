"""La ventana del calibrador se elige sin leer el OOT."""

import numpy as np
import polars as pl
import pytest

from dm_credit.modeling import calibration_window as cw


def frame(seed=0, oot_targets=None):
    rng = np.random.default_rng(seed)
    weeks = np.repeat(np.arange(60, 92), 400)
    raw = rng.uniform(0.01, 0.2, len(weeks))
    # La tasa real cae a la mitad desde la semana 66, como en Home Credit.
    rate = np.where(weeks < 66, raw, raw / 2)
    target = (rng.uniform(size=len(weeks)) < rate).astype(int)
    if oot_targets is not None:
        target = np.where(weeks >= 74, oot_targets(len(weeks), rng), target)
    return pl.DataFrame(
        dict(WEEK_NUM=weeks, raw_score=raw, calibrated_score=raw, target=target)
    )


def test_selection_rejects_oot_weeks():
    with pytest.raises(ValueError, match="desarrollo"):
        cw.select_window(frame())


def test_selection_ignores_oot_labels():
    base = cw.run(frame())
    flipped = cw.run(frame(oot_targets=lambda n, rng: rng.integers(0, 2, n)))
    assert base["window"] == flipped["window"]
    assert base["selection"].equals(flipped["selection"])
    assert base["fit_weeks"] == [74 - base["window"], 73]


def test_recent_window_fixes_the_shift():
    result = cw.run(frame())
    official, corrected = result["comparison"]["relative_error"].to_list()
    assert corrected < 0.2 < official
