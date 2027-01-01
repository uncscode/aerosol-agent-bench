"""Public diagnostic checks for the six-pair chamber design."""

import numpy as np
import pytest

from problems.discovery import ANCHORS, _experiment, extend
from reports.resolution import signals, simulate


def test_normalized_observations_match_solved_chambers():
    field, scale = ANCHORS["23"]
    for i in range(25):
        code, rates, _ = _experiment("23", i)
        inputs, _ = extend("23", i, {field: scale * 3}, 0)
        observed = np.log(
            np.array(inputs["observed"]) / [1.25e9, 1.25e9, 1.25e-8, 1.25e-8, 1e-8]
        )
        np.testing.assert_allclose(
            signals(code, [[r for r in rates if r]])[0], observed, atol=1e-14
        )


def test_difficulty_affects_recovery():
    dry = simulate(0.04, 99, 100, 12)
    noisy = simulate(0.7, 99, 100, 12)
    assert noisy == simulate(0.7, 99, 100, 12)
    assert dry["balanced_accuracy"] > noisy["balanced_accuracy"] + 0.30
    for row in (dry, noisy):
        matrix = np.array(row["rows_true_columns_predicted"])
        assert matrix.shape == (6, 6)
        assert all(matrix.sum(axis=1) == 100)
        assert row["balanced_accuracy"] == pytest.approx(np.trace(matrix) / 600)
        for i, (left, right) in enumerate(row["recall_wilson95"]):
            assert left <= matrix[i, i] / 100 <= right
