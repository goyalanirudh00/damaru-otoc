"""Trotterised circuit plug-in: the doc's four tests, plus wiring checks."""
from pathlib import Path

import numpy as np
import pytest

from engine.couplings import build_couplings
from engine.echo import tardis_circuit as tc
from engine.echo import tardis_exact as ex
from engine.fit import predict
from engine.geometry import build_geometry
from engine.spec import load_spec

SPECS = Path(__file__).parent.parent / "specs"


def setup(name):
    spec = load_spec(SPECS / f"{name}.yaml")
    p, spins = spec["params"], spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    return spec, D, spins


@pytest.fixture(scope="module")
def toy():
    return setup("toy3")


@pytest.fixture(scope="module")
def toluene():
    return setup("toluene")


def one_point(proto, ds=-1, t=None):
    """Protocol reduced to one dataset and one time, to keep toluene tests fast."""
    d = proto["datasets"][ds]
    return {**proto, "datasets": [d], "times_ms": [t or proto["times_ms"][-1]]}, d["name"]


@pytest.mark.parametrize("order", [1, 2])
def test_no_poke_returns_to_start_even_with_coarse_ticks(toluene, order):
    spec, D, spins = toluene
    proto, name = one_point({**spec["protocol"], "poke_angle": 0.0, "trotter_order": order, "trotter_dt_ms": 0.4})
    assert tc.simulate_echo(D, proto, spins)[name][0] == pytest.approx(1.0, abs=1e-10)


def test_circuit_matches_exact_within_0p001_everywhere_on_toy(toy):
    spec, D, spins = toy
    proto = {**spec["protocol"], "trotter_dt_ms": 0.01}
    c, e = tc.simulate_echo(D, proto, spins), ex.simulate_echo(D, proto, spins)
    assert max(np.abs(c[k] - e[k]).max() for k in e) < 1e-3


def test_circuit_matches_exact_within_0p001_on_toluene_at_spec_tick(toluene):
    spec, D, spins = toluene
    proto, name = one_point(spec["protocol"])            # d5 at the last time
    assert proto["trotter_dt_ms"] == 0.0125
    assert tc.simulate_echo(D, proto, spins)[name][0] == pytest.approx(ex.simulate_echo(D, proto, spins)[name][0], abs=1e-3)


def test_gap_shrinks_with_tick_and_faster_for_symmetric_order(toluene):
    # Worst gap over several times: at any single time the error can cancel by accident.
    spec, D, spins = toluene
    d = spec["protocol"]["datasets"][-1]
    proto = {**spec["protocol"], "datasets": [d], "times_ms": [1.134, 2.268, 3.402]}
    exact = ex.simulate_echo(D, proto, spins)[d["name"]]

    def gap(order, dt):
        c = tc.simulate_echo(D, {**proto, "trotter_order": order, "trotter_dt_ms": dt}, spins)[d["name"]]
        return np.abs(c - exact).max()

    g = {(o, dt): gap(o, dt) for o in (1, 2) for dt in (0.1, 0.05, 0.025)}
    for order in (1, 2):
        assert g[order, 0.025] < g[order, 0.05] < g[order, 0.1]
    assert g[2, 0.05] / g[2, 0.025] > 3                  # second order: about 4x per halving
    assert g[2, 0.025] < g[1, 0.025] / 2


def test_random_starts_match_the_trace(toy):
    spec, D, spins = toy
    proto = {**spec["protocol"], "trotter_dt_ms": 0.05}
    d, t = proto["datasets"][-1], 3.0
    F = tc.simulate_echo(D, {**proto, "datasets": [d], "times_ms": [t]}, spins)[d["name"]][0]
    mean, err = tc.sample_echo(D, proto, spins, d["phi"], t * 1e-3, 40_000, np.random.default_rng(1))
    assert abs(mean - F) < 4 * err
    assert err < 0.006


def test_gate_list_is_what_the_fast_path_simulates(toy, toluene):
    spec, D, spins = toy
    proto = {**spec["protocol"], "trotter_dt_ms": 0.5}
    d, t = proto["datasets"][-1], 2.0e-3
    gates = tc.echo_circuit(D, proto, spins, d["phi"], t)
    assert np.allclose(tc.unitary(gates, 3), tc.echo_unitary(D, proto, spins, d["phi"], t))

    spec, D, spins = toluene                               # 9 qubits: compare on a few random states
    proto = {**spec["protocol"], "trotter_dt_ms": 1.0}
    d = proto["datasets"][-1]
    rng = np.random.default_rng(0)
    psi = rng.normal(size=(512, 3)) + 1j * rng.normal(size=(512, 3))
    gates = tc.echo_circuit(D, proto, spins, d["phi"], t)
    assert np.allclose(tc.apply(gates, psi, 9), tc.echo_unitary(D, proto, spins, d["phi"], t) @ psi)
    counts = tc.gate_counts(gates)
    assert counts["rxx"] == counts["ryy"] == 2 * 2 * 2 * 28   # 2 ticks x 2 halves x (fwd+back sweep) x 28 pairs
    assert counts["ry"] == 2 * 8 and "rx" not in counts    # general-axis poke: RY(-b), RY(b) on each of 8 H


def test_spec_selects_the_circuit_plug_in(toy):
    spec, _, _ = toy
    spec = {**spec, "protocol": {**spec["protocol"], "echo_type": "tardis_circuit", "trotter_dt_ms": 0.01}}
    c = predict(spec, {})
    e = predict({**spec, "protocol": {**spec["protocol"], "echo_type": "tardis_exact"}}, {})
    assert max(np.abs(c[k] - e[k]).max() for k in e) < 1e-3


def test_unknown_trotter_order_is_rejected(tmp_path):
    text = (SPECS / "toluene.yaml").read_text().replace("trotter_order: 2", "trotter_order: 4")
    text = text.replace("../data/", str(SPECS.parent / "data") + "/")
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match="trotter_order"):
        load_spec(p)
