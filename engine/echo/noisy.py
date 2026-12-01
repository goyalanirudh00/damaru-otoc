"""Hardware noise model for the Trotterised echo circuit.

Every gate is followed by a depolarising channel on the qubits it touched, and the final
readout flips with a small probability. Rates are given the way device spec sheets quote
them: average gate error e (1 - average gate fidelity) and readout error. A depolarising
channel on d = 2^k levels with average error e replaces the qubits' state by the maximally
mixed one with probability p = e * d / (d - 1).

Z rotations are "virtual" on most devices (a change of reference frame, no physical pulse),
so they are noise-free unless virtual_rz is False.

The echo is evaluated exactly, not by sampling. The random-start estimator averages
sign(start) x outcome over random starts; by linearity that equals one run of the noisy
channel E on the traceless operator A / 2^N (A = probe Pauli):

    F_noisy = (1 - 2 e_readout) * Tr[A E(A / 2^N)]

which reduces to tardis_circuit's F when every error rate is 0.
"""
from dataclasses import dataclass

import numpy as np

from .tardis_circuit import Gate, _PAULI, _op, echo_circuit, gate_matrix


@dataclass(frozen=True)
class Noise:
    e1: float = 0.0             # average error per single-qubit gate
    e2: float = 0.0             # average error per two-qubit gate
    readout: float = 0.0        # probability a measurement reports the wrong outcome
    virtual_rz: bool = True     # Z rotations are free of error

    def p(self, g: Gate) -> float:
        if g.kind == "rz" and self.virtual_rz:
            return 0.0
        k = len(g.qubits)
        d = 2**k
        return (self.e1 if k == 1 else self.e2) * d / (d - 1)


def _apply_gate(T: np.ndarray, g: Gate, N: int) -> np.ndarray:
    """rho -> U rho U^dag on rho stored as T with axes (rows..., cols...)."""
    k = len(g.qubits)
    U = gate_matrix(g).reshape((2,) * (2 * k))
    rows = list(g.qubits)
    cols = [N + q for q in g.qubits]
    T = np.tensordot(U, T, axes=(list(range(k, 2 * k)), rows))
    T = np.moveaxis(T, list(range(k)), rows)
    T = np.tensordot(U.conj(), T, axes=(list(range(k, 2 * k)), cols))
    return np.moveaxis(T, list(range(k)), cols)


def _depolarise(T: np.ndarray, qubits: tuple[int, ...], p: float, N: int) -> np.ndarray:
    """rho -> (1 - p) rho + p * Tr_Q(rho) (x) I_Q / 2^k."""
    k = len(qubits)
    axes = list(qubits) + [N + q for q in qubits]
    M = np.moveaxis(T, axes, list(range(2 * k)))          # (rows_Q..., cols_Q..., rest...)
    d = 2**k
    flat = M.reshape((d, d) + M.shape[2 * k:])
    red = np.trace(flat, axis1=0, axis2=1)
    mixed = np.zeros_like(flat)
    idx = np.arange(d)
    mixed[idx, idx] = red / d
    flat = (1 - p) * flat + p * mixed
    return np.moveaxis(flat.reshape(M.shape), list(range(2 * k)), axes)


def run(gates: list[Gate], rho: np.ndarray, N: int, noise: Noise) -> np.ndarray:
    T = rho.reshape((2,) * (2 * N))
    for g in gates:
        T = _apply_gate(T, g, N)
        p = noise.p(g)
        if p:
            T = _depolarise(T, g.qubits, p, N)
    return T.reshape(2**N, 2**N)


def noisy_echo(D, protocol, spins, phi: float, t_s: float, noise: Noise, *, poke: bool = True) -> float:
    """Echo signal F at one time, as a noisy device would report it (in the limit of many shots).
    poke=False gives the no-poke reference: 1 on a perfect device, below 1 only from noise."""
    N = len(spins)
    names = [s["name"] for s in spins]
    S = _op(_PAULI[protocol.get("probe_op", "x")] * 2, names.index(protocol["probe"]), N)
    proto = protocol if poke else {**protocol, "poke_angle": 0.0}
    gates = echo_circuit(D, proto, spins, phi, t_s)
    out = run(gates, S / 2**N, N, noise)
    return float((1 - 2 * noise.readout) * np.trace(S @ out).real)
