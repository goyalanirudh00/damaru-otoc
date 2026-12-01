"""Noise model: reduces to the ideal circuit, and its channel is standard depolarising noise."""
from pathlib import Path

import numpy as np
import pytest

from engine.couplings import build_couplings
from engine.echo import tardis_circuit as tc
from engine.echo.noisy import Noise, _depolarise, noisy_echo, run
from engine.echo.tardis_circuit import Gate
from engine.geometry import build_geometry
from engine.spec import load_spec

SPECS = Path(__file__).parent.parent / "specs"


@pytest.fixture(scope="module")
def toy():
    spec = load_spec(SPECS / "toy3.yaml")
    p, spins = spec["params"], spec["molecule"]["spins"]
    D = build_couplings(build_geometry(spec["molecule"], p), spec["environment"], p, spins)
    proto = {**spec["protocol"], "trotter_dt_ms": 0.25}
    return D, proto, spins, proto["datasets"][-1]["phi"], 3e-3      # noisy_echo's argument order


def ideal(toy):
    D, proto, spins, phi, t = toy
    d = {**proto["datasets"][-1], "times_ms": [t * 1e3]}
    return tc.simulate_echo(D, {**proto, "datasets": [d]}, spins)[d["name"]][0]


def test_zero_noise_equals_the_ideal_circuit(toy):
    assert noisy_echo(*toy, Noise()) == pytest.approx(ideal(toy), abs=1e-12)


def test_readout_error_scales_the_signal_by_1_minus_2r(toy):
    assert noisy_echo(*toy, Noise(readout=0.03)) == pytest.approx(0.94 * ideal(toy), abs=1e-12)


def test_gate_noise_lowers_the_no_poke_echo_monotonically(toy):
    vals = [noisy_echo(*toy, Noise(e1=e / 10, e2=e), poke=False) for e in (0.0, 1e-3, 1e-2)]
    assert vals[0] == pytest.approx(1.0, abs=1e-12)
    assert vals[0] > vals[1] > vals[2] > 0


def test_full_depolarising_on_the_probe_erases_the_signal(toy):
    # e2 = 3/4 is p = 1: every two-qubit gate replaces its qubits with noise, and the probe has some
    assert noisy_echo(*toy, Noise(e2=0.75)) == pytest.approx(0.0, abs=1e-12)


def test_virtual_z_rotations_are_noise_free():
    rho = np.diag([0.7, 0.1, 0.15, 0.05]).astype(complex)
    rho[0, 3] = rho[3, 0] = 0.1
    gates = [Gate("rz", (0,), 0.3), Gate("rz", (1,), -1.2)]
    U = tc.unitary(gates, 2)
    assert np.allclose(run(gates, rho, 2, Noise(e1=0.5)), U @ rho @ U.conj().T)
    assert not np.allclose(run(gates, rho, 2, Noise(e1=0.5, virtual_rz=False)), U @ rho @ U.conj().T)


def test_depolarising_channel_matches_its_pauli_form():
    """(1-p) rho + p Tr_k(rho) (x) I/2 == (1 - 3p/4) rho + p/4 (X rho X + Y rho Y + Z rho Z) on qubit k."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    p = 0.3
    for k in (0, 1):
        got = _depolarise(rho.reshape((2,) * 4), (k,), p, 2).reshape(4, 4)
        paulis = [tc._op(P * 2, k, 2) for P in (tc._PAULI["x"], tc._PAULI["y"], tc._PAULI["z"])]
        want = (1 - 3 * p / 4) * rho + p / 4 * sum(P @ rho @ P.conj().T for P in paulis)
        assert np.allclose(got, want)
