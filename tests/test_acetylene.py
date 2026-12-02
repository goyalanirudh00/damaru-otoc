"""Acetylene hardware molecule: three spins (13C, two H) with the paper's echo settings."""
from pathlib import Path

import numpy as np
import pytest

from engine.couplings import build_couplings
from engine.echo import tardis_circuit as tc
from engine.echo import tardis_exact as ex
from engine.fit import fit
from engine.geometry import build_geometry
from engine.spec import load_spec

SPEC = Path(__file__).parent.parent / "specs" / "acetylene_hw.yaml"


@pytest.fixture(scope="module")
def setup():
    spec = load_spec(SPEC)
    p, spins = spec["params"], spec["molecule"]["spins"]
    pos = build_geometry(spec["molecule"], p)
    return spec, build_couplings(pos, spec["environment"], p, spins), spins, pos


def test_geometry_is_linear_acetylene(setup):
    spec, D, spins, pos = setup
    assert np.allclose(pos[:, 1:], 0)                                     # all on one axis
    assert pos[2, 0] - pos[1, 0] == pytest.approx(3.329)                  # H-H
    assert pos[0, 0] - pos[1, 0] == pytest.approx(1.063)                  # bonded C-H


def test_echo_dips_and_the_circuit_follows_it(setup):
    spec, D, spins, _ = setup
    pr = spec["protocol"]
    exact = ex.simulate_echo(D, pr, spins)["d1"]
    circuit = tc.simulate_echo(D, pr, spins)["d1"]
    assert exact[-1] < 0.35                                               # a clear dip by 2 ms
    assert np.abs(circuit - exact).max() < 2e-3                           # 0.25 ms ticks are enough
    gates = tc.echo_circuit(D, pr, spins, 0.0, max(pr["times_ms"]) * 1e-3)
    assert sum(len(g.qubits) == 2 for g in gates) <= 128                  # hardware budget


def test_fit_recovers_the_distance(setup):
    spec, D, spins, _ = setup
    pr = spec["protocol"]
    t = np.asarray(pr["times_ms"], dtype=float)
    res = fit(spec, data={"d1": (t, ex.simulate_echo(D, pr, spins)["d1"])})
    assert res.best["d_hh"] == pytest.approx(3.329, abs=1e-3)
