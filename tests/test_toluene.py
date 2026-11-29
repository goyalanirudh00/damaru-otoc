"""Build step 3: toluene geometry, couplings, echo and recovery from synthetic data at 2.46 Å."""
from pathlib import Path

import numpy as np
import pytest

from engine.couplings import build_couplings
from engine.echo import simulate_echo
from engine.fit import fit, predict
from engine.geometry import _aryl_methyl, build_geometry
from engine.spec import load_curves, load_spec

ROOT = Path(__file__).parent.parent
SPEC = ROOT / "specs" / "toluene.yaml"


@pytest.fixture(scope="module")
def spec():
    return load_spec(SPEC)


def idx(spec, name):
    return [s["name"] for s in spec["molecule"]["spins"]].index(name)


def test_ring_cc_distances(spec):
    atoms = _aryl_methyl(spec["molecule"]["geometry"])
    ring = [atoms[f"C{k}"] for k in range(1, 7)]
    for k in range(6):
        assert np.linalg.norm(ring[k] - ring[(k + 1) % 6]) == pytest.approx(1.39)


def test_z_om_moves_only_ortho_meta_hydrogens(spec):
    a = build_geometry(spec["molecule"], {"z_om": 2.46})
    b = build_geometry(spec["molecule"], {"z_om": 2.52})
    assert a.shape == (12, 9, 3)                      # 12 methyl rotor angles x 9 spins
    moved = {s["name"] for k, s in enumerate(spec["molecule"]["spins"]) if not np.allclose(a[:, k], b[:, k])}
    assert moved == {"H2", "H3", "H5", "H6"}
    for z, pos in ((2.46, a), (2.52, b)):
        assert np.linalg.norm(pos[0, idx(spec, "H2")] - pos[0, idx(spec, "H3")]) == pytest.approx(z)
        assert np.linalg.norm(pos[0, idx(spec, "H6")] - pos[0, idx(spec, "H5")]) == pytest.approx(z)


def test_methyl_hydrogens_equivalent_after_averaging(spec):
    p = spec["params"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spec["molecule"]["spins"])
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    m = [idx(spec, n) for n in ("HM1", "HM2", "HM3")]
    assert np.allclose(D[0, m], D[0, m[0]], rtol=1e-9)   # each methyl H couples equally to M


def test_toluene_echo_invariants(spec):
    p = spec["params"]
    spins = spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    one = {**spec["protocol"], "datasets": spec["protocol"]["datasets"][-1:]}
    assert simulate_echo(D, {**one, "times_ms": [0.0]}, spins)["d5"][0] == pytest.approx(1, abs=1e-12)
    assert np.allclose(simulate_echo(D, {**one, "poke_angle": 0.0}, spins)["d5"], 1, atol=1e-10)
    curve, cone = simulate_echo(D, {**one, "times_ms": [0.0, 2.0, 4.0]}, spins, return_cone=True)
    assert curve["d5"].max() <= 1 + 1e-12 and curve["d5"][-1] < 0.9
    assert cone["d5"].shape == (3, 9)
    assert np.allclose(cone["d5"][0], np.eye(9)[0], atol=1e-10)


def test_fitter_recovers_2p46_from_synthetic_data(spec):
    t = np.asarray(spec["protocol"]["times_ms"], dtype=float)
    data = {k: (t, v) for k, v in predict(spec, {"z_om": 2.46}).items()}
    res = fit(spec, data=data)                         # starts at fit.init: z_om 2.40, S off by 20%
    assert res.best["z_om"] == pytest.approx(2.46, abs=1e-3)
    assert res.best["S_xx"] == pytest.approx(spec["params"]["S_xx"], rel=1e-2)
    assert res.jac.shape == (5 * len(t), 3)


@pytest.mark.skipif(not (ROOT / "data" / "toluene_curves.csv").exists(), reason="step 4: real curves not extracted yet")
def test_real_data_gives_2p47(spec):
    res = fit(spec, data=load_curves(spec["data"]["real_curves"]))
    assert res.best["z_om"] == pytest.approx(2.47, abs=0.01)
