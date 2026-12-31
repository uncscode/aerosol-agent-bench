"""Public synthetic checks using only the repository's locked environment."""

import json
import math

import pytest

from problems import particula


def test_catalog():
    assert len(particula.TITLES) == len(set(particula.TITLES)) == 10
    assert len(particula.KERNELS) == 10
    assert len({tuple(row) for row in particula.KERNELS}) == 10
    for row in particula.KERNELS:
        assert row and all(name.isidentifier() for name in row)
    for index in (-1, 10):
        with pytest.raises(IndexError):
            particula.build(index, 0)
        with pytest.raises(IndexError):
            particula.native(index, {})


@pytest.mark.parametrize("index", range(10), ids=particula.TITLES)
def test_seeded_public_contract(index):
    prompt, inputs, expected = particula.build(index, 17)
    assert (prompt, inputs, expected) == particula.build(index, 17)
    _, other_inputs, other_expected = particula.build(index, 18)
    assert inputs != other_inputs and expected != other_expected
    assert expected.keys() == other_expected.keys()
    assert inputs.keys().isdisjoint(expected)
    assert len(expected) >= 2
    for name, value in expected.items():
        assert name in prompt
        assert isinstance(value, float) and math.isfinite(value)
    json.dumps([prompt, inputs, expected], allow_nan=False)


@pytest.mark.parametrize("index", range(10), ids=particula.TITLES)
@pytest.mark.parametrize("seed", [0, 63, 2**49 + 15])
def test_native_matches_independent_reference(index, seed):
    _, inputs, expected = particula.build(index, seed)
    public = json.loads(json.dumps(inputs))
    answer = particula.native(index, public)
    assert inputs == public
    assert answer.keys() == expected.keys()
    json.dumps(answer, allow_nan=False)
    for key, value in expected.items():
        assert answer[key] == pytest.approx(value, rel=1e-5, abs=1e-30), key


@pytest.mark.parametrize("seed", [2, 7, 59])
def test_reference_budgets_and_physical_bounds(seed):
    def case(i):
        return particula.build(i, seed)[1:]

    _, collisions = case(0)
    assert 0 < collisions["cross_fraction"] < 1
    assert collisions["events_m3_s"] > 0 and collisions["crossover_m2_s3"] > 0

    x, wall = case(1)
    rate = wall["flow_m3_s"] / math.prod(x["dimensions_m"])
    ventilation = (
        rate * x["duration_s"] * (wall["survival"] - 1) / math.log(wall["survival"])
    )
    assert 0 < ventilation < 1
    assert wall["survival"] + wall["wall_fraction"] + ventilation == pytest.approx(1)

    x, ccn = case(2)
    assert 0 < ccn["fraction_a"] < 1
    assert 0 < ccn["external_fraction"] < 1
    assert 0 < ccn["internal_fraction"] < 1
    assert (ccn["cutoff_m"] < x["median_dry_m"]) == (ccn["internal_fraction"] > 0.5)

    x, pulse = case(3)
    inventory = x["numbers_m3"][0] * x["initial_kg_each"][0]
    assert 0 < pulse["scale"] < 1
    assert pulse["release_kg_m3"] == pytest.approx(inventory, rel=1e-13, abs=1e-30)
    assert pulse["fine_gain_kg_m3"] + pulse["coarse_gain_kg_m3"] == pytest.approx(
        x["gas_kg_m3"] + inventory, rel=1e-13, abs=1e-30
    )

    x, growth = case(4)
    early_flux = x["entry_flux_m3_s"] * growth["survival_intermediate"]
    assert x["exit_flux_m3_s"] < growth["improved_flux_m3_s"] < early_flux
    assert growth["improved_flux_m3_s"] ** 2 == pytest.approx(
        early_flux * x["exit_flux_m3_s"]
    )

    _, dust = case(5)
    assert 10e-6 < dust["cutoff_m"] < 150e-6
    assert 0.1 < dust["reynolds"] < 1000
    assert 0 < dust["mass_fraction"] < 1

    _, mixing = case(6)
    # Equal coating mass fraction maximizes the mean binary entropy.
    assert 0 < mixing["area_index"] < mixing["mass_index"] < 1
    assert 1 < mixing["bulk_diversity"] <= 4

    _, optics = case(7)
    assert 0 < optics["albedo"] < 1
    assert optics["extinction_m_inv"] > 0

    x, equilibrium = case(8)
    assert 0 < equilibrium["condensed_fraction"] < equilibrium["flat_fraction"] < 1
    liquid = (
        4
        * math.pi
        / 3
        * x["density_kg_m3"]
        * x["number_m3"]
        * (equilibrium["wet_radius_m"] ** 3 - x["dry_radius_m"] ** 3)
    )
    assert liquid + equilibrium["gas_kg_m3"] == pytest.approx(
        x["volatile_kg_m3"], rel=1e-13, abs=1e-30
    )

    _, charge = case(9)
    assert 0 < charge["positive_fraction"] + charge["negative_fraction"] < 1
    assert charge["negative_fraction"] < charge["negative_event_fraction"] < 1
