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


def test_noiseless_route_recovers_all_six_pairs_and_both_interventions():
    from problems.discovery import PAIRS
    from reports.recoverability import check_route, invert_exact, normalized

    seen = set()
    for seed in range(200):
        key = f"{seed % 50 + 1:02d}"
        field, scale = ANCHORS[key]
        anchor = scale * (0.1 + seed / 100)
        exact, truth = extend(key, seed, {field: anchor}, 0)
        check_route(exact, anchor, truth)
        code, rates, _ = _experiment(key, seed)
        seen.add(code)
        recovered = invert_exact(normalized(exact, anchor))
        np.testing.assert_allclose(recovered, rates, atol=1e-13, rtol=1e-10)
    assert seen == set(PAIRS)
    with pytest.raises(ValueError, match="reconstruction"):
        check_route(exact, anchor, {**truth, "treated_mass_kg_m3": 0})


def test_reference_route_uses_all_alternatives_and_allows_misleading_data():
    from problems.discovery import PAIRS
    from reports.recoverability import normalized
    from reports.resolution import log_posterior, quadrature

    field, scale = ANCHORS["01"]
    grid = quadrature(24)
    found = set()
    for seed in range(40):
        ch, truth = extend("01", seed, {field: scale}, 0.18)
        z = np.log(normalized(ch, scale)) @ grid[0]
        p = np.exp(log_posterior(z[None, :], 0.18, grid)[0])
        assert p.sum() == pytest.approx(1) and (p > 0).all()
        found.add(PAIRS[np.argmax(p)] == truth["pair_code"])
    assert found == {False, True}
