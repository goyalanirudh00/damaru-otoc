"""The Qiskit translation and the hardware toy: checked locally before anything runs on qBraid."""
from pathlib import Path

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
from qiskit.quantum_info import Operator, Statevector  # noqa: E402

from engine.couplings import build_couplings  # noqa: E402
from engine.echo import qiskit_export as qx  # noqa: E402
from engine.echo import tardis_circuit as tc  # noqa: E402
from engine.echo import tardis_exact as ex  # noqa: E402
from engine.fit import fit, predict  # noqa: E402
from engine.geometry import build_geometry  # noqa: E402
from engine.spec import load_spec  # noqa: E402

SPECS = Path(__file__).parent.parent / "specs"


def setup(name):
    spec = load_spec(SPECS / f"{name}.yaml")
    p, spins = spec["params"], spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    return spec, D, spins


@pytest.fixture(scope="module")
def hw():
    return setup("toy3_hw")


def probe_p0(qc, probe):
    return Statevector(qc.remove_final_measurements(inplace=False)).probabilities([probe])[0]


@pytest.mark.parametrize("name, dt", [("toy3_hw", 0.25), ("toluene", 1.0)])
def test_qiskit_circuit_is_the_same_unitary(name, dt):
    spec, D, spins = setup(name)
    proto = {**spec["protocol"], "trotter_dt_ms": dt}
    d = proto["datasets"][-1]
    gates = tc.echo_circuit(D, proto, spins, d["phi"], 2e-3)
    N = len(spins)
    qc = qiskit.QuantumCircuit(N)
    qx.add_gates(qc, gates)
    # Qiskit's matrices put qubit 0 last; ours put it first
    assert np.allclose(Operator(qc.reverse_bits()).data, tc.unitary(gates, N))


@pytest.mark.parametrize("poke", [True, False])
def test_eight_starts_give_the_circuit_echo_exactly(hw, poke):
    spec, D, spins = hw
    proto = spec["protocol"]
    d = proto["datasets"][0]
    for t in proto["times_ms"]:
        circuits = qx.all_starts(D, proto, spins, d["phi"], t * 1e-3, poke=poke)
        assert len(circuits) == 8
        got = np.mean([sign * (2 * probe_p0(qc, 0) - 1) for sign, qc in circuits])
        want = tc.simulate_echo(D, {**proto, "poke_angle": proto["poke_angle"] if poke else 0.0,
                                    "times_ms": [t]}, spins)[d["name"]][0]
        assert got == pytest.approx(want, abs=1e-10)
        if not poke:
            assert got == pytest.approx(1.0, abs=1e-10)


def test_shot_counts_score_to_the_echo(hw):
    spec, D, spins = hw
    proto = spec["protocol"]
    d = proto["datasets"][0]
    t = 1.5
    circuits = qx.all_starts(D, proto, spins, d["phi"], t * 1e-3)
    shots = 2000                                         # per start: 16,000 shots in all
    results = []
    for k, (sign, qc) in enumerate(circuits):
        sv = Statevector(qc.remove_final_measurements(inplace=False))
        sv.seed(k)
        counts = sv.sample_counts(shots, qargs=[0])
        results.append((sign, counts))
    F = tc.simulate_echo(D, {**proto, "times_ms": [t]}, spins)[d["name"]][0]
    assert qx.score(results) == pytest.approx(F, abs=4 * np.sqrt((1 - F**2) / (8 * shots)) + 1e-3)


def test_hardware_toy_is_small_and_close_to_exact(hw):
    spec, D, spins = hw
    proto = spec["protocol"]
    d = proto["datasets"][0]
    circ = tc.simulate_echo(D, {**proto, "echo_type": "tardis_circuit"}, spins)[d["name"]]
    exact = ex.simulate_echo(D, proto, spins)[d["name"]]
    assert np.abs(circ - exact).max() < 0.012
    assert exact.min() < 0.65                            # a large, visible drop
    gates = tc.echo_circuit(D, proto, spins, d["phi"], max(proto["times_ms"]) * 1e-3)
    assert sum(len(g.qubits) == 2 for g in gates) == 128


def test_fit_recovers_the_hidden_distance_from_circuit_curves(hw):
    spec, D, spins = hw
    # data made by the circuit plug-in (what a perfect device would report), fitted with the exact one
    data_curves = predict({**spec, "protocol": {**spec["protocol"], "echo_type": "tardis_circuit"}}, {})
    t = np.asarray(spec["protocol"]["times_ms"], dtype=float)
    res = fit(spec, data={k: (t, v) for k, v in data_curves.items()})
    assert res.best["d_hh"] == pytest.approx(3.5, abs=0.05)
