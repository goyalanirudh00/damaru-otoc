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
    three = {**spec, "fit": {**spec["fit"], "params": ["z_om", "S_xx", "S_yy"]}}   # the full fitter
    res = fit(three, init={"S_xx": 0.15, "S_yy": -0.03}, data=data)                 # z_om 2.40, S off 15-70%
    assert res.best["z_om"] == pytest.approx(2.46, abs=1e-3)
    assert res.best["S_xx"] == pytest.approx(spec["params"]["S_xx"], rel=1e-2)
    assert res.jac.shape == (5 * len(t), 3)


@pytest.mark.skipif(not (ROOT / "data" / "toluene_curves.csv").exists(), reason="step 4: real curves not extracted yet")
def test_real_data_gives_2p47(spec):
    res = fit(spec, data=load_curves(spec["data"]["real_curves"]))
    assert res.best["z_om"] == pytest.approx(2.47, abs=0.01)     # the paper's classical fit: 2.47 +- 0.01


def test_echo_reproduces_the_papers_double_quantum_model(spec):
    """No fitting: at the paper's values our echo is the light-grey curve of Fig. S14."""
    import csv
    model: dict[str, list] = {}
    with open(ROOT / "data" / "paper_s14_dq_model.csv") as f:
        for r in csv.DictReader(f):
            model.setdefault(r["dataset"], []).append((float(r["t_ms"]), float(r["model"])))
    proto = {**spec["protocol"], "datasets": [{**d, "times_ms": [t for t, _ in model[d["name"]]]}
                                              for d in spec["protocol"]["datasets"]]}
    ours = predict(spec, {}, proto)
    for name, pts in model.items():
        assert np.abs(ours[name] - np.array([m for _, m in pts])).max() < 0.02


def _toy_rig(spec):
    """Toluene couplings and protocol cut to one short echo time, for quick plug-in checks."""
    p, spins = spec["params"], spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    return D, spins, {**spec["protocol"], "datasets": spec["protocol"]["datasets"][-1:], "times_ms": [0.756, 2.268]}


def test_poke_angles_come_from_chemical_shifts(spec):
    a = spec["protocol"]["poke_angle"]
    k = spec["protocol"]["poke_rad_per_hz"]
    assert set(a) == set(spec["protocol"]["poke_group"])
    assert a["HM1"] == pytest.approx(-2348 * k) and a["H4"] == pytest.approx(19 * k)
    assert a["HM1"] == pytest.approx(-3.528, abs=1e-3)          # Eq. S33 with n.I (S34's sigma would double it)


def test_general_axis_poke_matches_its_definition(spec):
    from scipy.linalg import expm
    from engine.echo.tardis_exact import _SX, _SY, _SZ, poke_unitary
    spins = [{"name": "A", "type": "H"}, {"name": "B", "type": "H"}]
    proto = {"poke_group": ["A", "B"], "poke_angle": {"A": 0.3, "B": -1.1}, "poke_axis": [0, 2, 1]}
    n = np.array([0, 2, 1]) / np.sqrt(5)
    nI = n[0] * _SX + n[1] * _SY + n[2] * _SZ
    want = np.kron(expm(-0.3j * nI), expm(1.1j * nI))
    assert np.allclose(poke_unitary(proto, spins), want)
    # a vector along x is the same poke as the named axis
    assert np.allclose(poke_unitary({**proto, "poke_axis": [3, 0, 0]}, spins),
                       poke_unitary({**proto, "poke_axis": "x"}, spins))


def test_circuit_poke_gates_equal_the_exact_poke(spec):
    from engine.echo import tardis_circuit as tc
    from engine.echo.tardis_exact import poke_unitary
    spins = spec["molecule"]["spins"]
    U = tc.unitary(tc.poke(spec["protocol"], spins), len(spins))
    P = poke_unitary(spec["protocol"], spins)
    phase = np.vdot(P.ravel(), U.ravel()) / np.vdot(P.ravel(), P.ravel())
    assert abs(abs(phase) - 1) < 1e-10 and np.allclose(U, phase * P, atol=1e-10)   # equal up to global phase


def test_j_term_adds_pi_j_to_the_hc_coupling(spec):
    from engine.echo.tardis_exact import coupling_hamiltonian
    D, spins, proto = _toy_rig(spec)
    with_j = coupling_hamiltonian(D, proto, spins)
    without = coupling_hamiltonian(D, {**proto, "j_hc_hz": {}}, spins)
    D2 = D.copy()
    for name, j in proto["j_hc_hz"].items():
        k = idx(spec, name)
        D2[0, k] = D2[k, 0] = D[0, k] + np.pi * j
    assert not np.allclose(with_j, without)
    assert np.allclose(with_j, coupling_hamiltonian(D2, {**proto, "j_hc_hz": {}}, spins))


def test_circuit_agrees_with_exact_on_the_paper_protocol(spec):
    from engine.echo import tardis_circuit as tc
    from engine.echo import tardis_exact as ex
    D, spins, proto = _toy_rig(spec)
    a = ex.simulate_echo(D, proto, spins)["d5"]
    b = tc.simulate_echo(D, proto, spins)["d5"]
    assert np.abs(a - b).max() < 1e-3
