"""Build step 2: the 3-spin toy through all four stages."""
from pathlib import Path

import numpy as np
import pytest

from engine.couplings import build_couplings, order_matrix
from engine.echo import simulate_echo
from engine.fit import fit, predict
from engine.geometry import build_geometry
from engine.spec import load_spec

SPEC = Path(__file__).parent.parent / "specs" / "toy3.yaml"


@pytest.fixture
def spec():
    return load_spec(SPEC)


def couplings(spec, **params):
    p = {**spec["params"], **params}
    pos = build_geometry(spec["molecule"], p)
    return build_couplings(pos, spec["environment"], p, spec["molecule"]["spins"])


def test_geometry_rule_sets_the_distance(spec):
    pos = build_geometry(spec["molecule"], {"d_hh": 2.2})
    assert np.linalg.norm(pos[1] - pos[2]) == pytest.approx(2.2)
    assert np.allclose(pos[0], spec["molecule"]["geometry"]["positions"]["M"])  # M not moved


def test_couplings_symmetric_zero_diagonal(spec):
    D = couplings(spec)
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0)
    assert np.all(D[~np.eye(3, dtype=bool)] != 0)


def test_doubling_distances_cuts_couplings_to_one_eighth(spec):
    p = spec["params"]
    pos = build_geometry(spec["molecule"], p)
    D1 = build_couplings(pos, spec["environment"], p, spec["molecule"]["spins"])
    D2 = build_couplings(2 * pos, spec["environment"], p, spec["molecule"]["spins"])
    assert np.allclose(D2, D1 / 8)


def test_order_matrix_traceless(spec):
    assert np.trace(order_matrix(spec["environment"], spec["params"])) == pytest.approx(0)


def test_signal_is_one_at_t0(spec):
    proto = {**spec["protocol"], "times_ms": [0.0]}
    for curve in simulate_echo(couplings(spec), proto, spec["molecule"]["spins"]).values():
        assert curve[0] == pytest.approx(1.0, abs=1e-12)


def test_no_poke_echo_stays_at_one(spec):
    proto = {**spec["protocol"], "poke_angle": 0.0}
    for curve in simulate_echo(couplings(spec), proto, spec["molecule"]["spins"]).values():
        assert np.allclose(curve, 1.0, atol=1e-12)


def test_poked_signal_never_exceeds_one_and_does_drop(spec):
    proto = {**spec["protocol"], "times_ms": np.linspace(0, 4, 41)}
    curves = simulate_echo(couplings(spec), proto, spec["molecule"]["spins"])
    allv = np.concatenate(list(curves.values()))
    assert allv.max() <= 1 + 1e-12
    assert allv.min() < 0.95


def test_cone_starts_on_probe_and_spreads(spec):
    proto = {**spec["protocol"], "times_ms": [0.0, 2.0]}
    curves, cone = simulate_echo(couplings(spec), proto, spec["molecule"]["spins"], return_cone=True)
    c = cone["d1"]
    assert c.shape == (2, 3)
    assert np.allclose(c[0], [1, 0, 0], atol=1e-12)
    assert c[1, 1:].max() > 1e-3
    assert set(curves) == set(cone)


def test_fitter_recovers_hidden_distance(spec):
    hidden = 1.80
    curves = predict(spec, {"d_hh": hidden})
    t = np.asarray(spec["protocol"]["times_ms"], dtype=float)
    data = {k: (t, v) for k, v in curves.items()}
    res = fit(spec, init={"d_hh": 2.10}, data=data)
    assert res.best["d_hh"] == pytest.approx(hidden, abs=1e-4)
    assert res.jac.shape == (2 * len(t), 1)          # sensitivity hook
    assert res.history[0] > res.loss
