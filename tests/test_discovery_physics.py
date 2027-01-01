"""Observable contract, forecast dynamics and uncertainty checks for public cases."""

import json
from math import isfinite

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from problems.catalog import IDS, assignment
from problems.discovery import ANCHORS, NOISE, PAIRS, _experiment, extend


def test_chamber_inputs_only_disclose_measurements_and_settings():
    assert ANCHORS.keys() == set(IDS)
    for key in IDS:
        subject, answers = assignment(key, 123, multistep=True)
        anchor, scale = ANCHORS[key]
        assert anchor in subject["followup_outputs"]
        assert answers[anchor] > 0 and scale > 0
        packet, truth = extend(key, 123, answers, NOISE[0])
        assert set(packet) == {"anchor", "scale", "sigma", "observed", "multipliers"}
        assert (packet["anchor"], packet["scale"]) == (anchor, scale)
        assert len(packet["observed"]) == 5 and len(packet["multipliers"]) == 4
        assert all(x > 0 for x in packet["observed"])
        assert all(0.1 <= x <= 2 for x in packet["multipliers"])
        assert set(truth) == {
            "pair_code",
            "control_n_m3",
            "control_mass_kg_m3",
            "treated_n_m3",
            "treated_mass_kg_m3",
        }
        assert all(
            type(v) in (int, float) and isfinite(v) and v > 0 for v in truth.values()
        )
        json.dumps([packet, truth], allow_nan=False)
        assert extend(key, 123, answers, NOISE[0]) == (packet, truth)
        loud, reference = extend(key, 123, answers, NOISE[-1])
        assert reference == truth and loud["multipliers"] == packet["multipliers"]
        assert loud["observed"] != packet["observed"]


def test_noiseless_observations_and_counterfactuals_against_normalized_ode():
    # Integration in fractions avoids a 17-order spread in state magnitudes.
    anchor, scale = ANCHORS["01"]
    value = 3 * scale
    n0, m0, t0 = 1.25e9, 1.25e-8, 1e-8

    def integrate(y0, rates, times):
        d, w, c, e = rates

        def rhs(_, y):
            n, m, t = y
            return [-(d + w) * n - c * n**2, -(d + w + e) * m, -d * t]

        result = solve_ivp(
            rhs,
            (0, times[-1]),
            y0,
            t_eval=times,
            rtol=1e-11,
            atol=1e-13,
            method="DOP853",
        )
        assert result.success
        return result.y.T

    seen = set()
    for seed in range(100):
        code, rates, factors = _experiment("01", seed)
        if code in seen:
            continue
        seen.add(code)
        assert sum(2**i for i, rate in enumerate(rates) if rate) == code
        assert all(0.00015 <= rate <= 0.0012 for rate in rates if rate)
        packet, answer = extend("01", seed, {anchor: value}, 0.0)
        assert answer["pair_code"] == code
        assert packet["multipliers"] == factors
        first, second, switch, control = integrate(
            [1, 1, 1], rates, [300, 600, 900, 2700]
        )
        treated = integrate(switch, np.multiply(rates, factors), [1800])[0]
        expected = [
            first[0] * n0,
            switch[0] * n0,
            second[1] * m0,
            switch[1] * m0,
            switch[2] * t0,
        ]
        np.testing.assert_allclose(packet["observed"], expected, rtol=1e-9, atol=0)
        for label, state in (("control", control), ("treated", treated)):
            np.testing.assert_allclose(
                [answer[label + "_n_m3"], answer[label + "_mass_kg_m3"]],
                [state[0] * n0, state[1] * m0],
                rtol=1e-9,
                atol=0,
            )
    assert seen == set(PAIRS) == {3, 5, 6, 9, 10, 12}


def test_shared_gain_and_independent_readout_errors():
    anchor, scale = ANCHORS["25"]
    answers = {anchor: scale}
    sigma = 0.25
    residuals = []
    for seed in range(5000):
        exact, _ = extend("25", seed, answers, 0)
        noisy, _ = extend("25", seed, answers, sigma)
        residuals.append(
            np.log(np.divide(noisy["observed"], exact["observed"])) / sigma
        )
    np.testing.assert_allclose(np.mean(residuals, axis=0), 0, atol=0.07)
    np.testing.assert_allclose(
        np.cov(residuals, rowvar=False), np.eye(5) + 0.25, atol=0.1
    )


@pytest.mark.parametrize("sigma", [-1, float("nan"), float("inf")])
def test_invalid_log_noise(sigma):
    with pytest.raises(ValueError, match="standard deviation"):
        extend("01", 42, {}, sigma)
