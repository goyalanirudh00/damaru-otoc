"""Translate the echo circuit into Qiskit circuits a device can run (build step 5).

Gate conventions match: Qiskit's RX, RZ, RXX, RYY and RZZ are exp(-i angle/2 P), as in
tardis_circuit.Gate, so each gate maps to one Qiskit gate with the same angle. Qubit k here is
Qiskit qubit k. Qiskit prints bitstrings with qubit 0 on the right, but only the probe is
measured, so the ordering never reaches the result.

Hardware cannot take the trace over all starting states that the simulators use. Instead each
starting state runs as its own circuit: the probe starts in the + or - state along x and every
other qubit in 0 or 1. For a small molecule all 2^N starts can run with equal shots, which makes
the average exact rather than random (the toy has 8). Each circuit ends by measuring the probe
along x; a shot scores +1 if the result matches the start and -1 if not, and the mean score
over all starts is F.

Two ways to build the echo in the middle of each circuit (`mode`):
- "trotter": the gate-by-gate Trotter circuit of tardis_circuit, the method that scales.
- "block": the exact echo V = U^dag P U as one N-qubit unitary, left to Qiskit's compiler. Any
  3-qubit unitary compiles to at most about 20 CNOTs (6 to 10 for the toy, against about 100 for
  the Trotter circuit), so the device adds far less noise. Building V needs the classical
  simulation, so this only works for small molecules: it shows the device, not the method.
"""
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from scipy.linalg import expm

from .tardis_circuit import Gate, inverse, n_ticks, tick
from .tardis_circuit import poke as poke_gates
from .tardis_exact import build_hamiltonian, poke_unitary

_GATES = {"rx": "rx", "ry": "ry", "rz": "rz", "rxx": "rxx", "ryy": "ryy", "rzz": "rzz"}


def add_gates(qc: QuantumCircuit, gates: list[Gate]) -> None:
    for g in gates:
        if g.angle == 0.0:
            continue                                   # e.g. the poke in a no-poke run
        getattr(qc, _GATES[g.kind])(g.angle, *g.qubits)


def echo_block(D, protocol, spins, phi: float, t_s: float) -> UnitaryGate:
    """The exact echo V = U^dag P U, U = exp(-i H t), as one gate. Our matrices put spin 0 on
    the most significant bit; Qiskit puts qubit 0 on the least, so apply it to qubits N-1 .. 0."""
    U = expm(-1j * build_hamiltonian(D, protocol, spins, phi) * t_s)
    return UnitaryGate(U.conj().T @ poke_unitary(protocol, spins) @ U, label="echo")


def start_circuit(gates: "list[Gate] | UnitaryGate", N: int, probe: int, sign: int, bits: tuple[int, ...]) -> QuantumCircuit:
    """One starting state: probe in |+> (sign +1) or |-> (sign -1) along x, qubit k in bits[k]
    (the probe's entry is ignored); then the echo; then the probe measured along x."""
    qc = QuantumCircuit(N, 1)
    for k, b in enumerate(bits):
        if k != probe and b:
            qc.x(k)
    if sign < 0:
        qc.x(probe)
    qc.h(probe)
    qc.barrier()
    if isinstance(gates, UnitaryGate):
        qc.append(gates, list(range(N - 1, -1, -1)))
    elif gates and isinstance(gates[0], list):          # segments: forward, poke, backward
        for k, seg in enumerate(gates):
            if k:
                qc.barrier()                            # keeps the compiler from cancelling across them
            add_gates(qc, seg)
    else:
        add_gates(qc, gates)
    qc.barrier()
    qc.h(probe)                                        # x-basis readout: outcome 0 means +1
    qc.measure(probe, 0)
    return qc


def all_starts(D, protocol, spins, phi: float, t_s: float, *, poke: bool = True,
               mode: str = "trotter") -> list[tuple[int, QuantumCircuit]]:
    """[(start sign, circuit)] for every starting state: 2 x 2^(N-1) circuits."""
    if protocol.get("probe_op", "x") != "x":
        raise NotImplementedError("hardware readout is built for probe_op: x")
    N = len(spins)
    probe = [s["name"] for s in spins].index(protocol["probe"])
    proto = protocol if poke else {**protocol, "poke_angle": 0.0}
    if mode == "trotter":
        # Forward, poke and backward as separate segments. Without the barriers between them a
        # compiler sees that forward then backward cancels when there is no poke, deletes every
        # gate, and the no-poke reference no longer carries the gate noise it is there to measure.
        n = n_ticks(t_s, proto)
        forward = tick(D, proto, spins, phi, t_s / n) * n
        gates = [forward, poke_gates(proto, spins), inverse(forward)]
    elif mode == "block":
        gates = echo_block(D, proto, spins, phi, t_s)
    else:
        raise ValueError(f"mode must be 'trotter' or 'block', not {mode!r}")
    others = [k for k in range(N) if k != probe]
    out = []
    for sign in (1, -1):
        for vals in product((0, 1), repeat=len(others)):
            bits = [0] * N
            for k, v in zip(others, vals):
                bits[k] = v
            out.append((sign, start_circuit(gates, N, probe, sign, tuple(bits))))
    return out


def score(results: list[tuple[int, dict[str, int]]]) -> float:
    """Mean score from [(start sign, counts)], weighting every start equally. counts maps the
    probe's measured bit ('0' or '1') to a number of shots."""
    total = 0.0
    for sign, counts in results:
        n = sum(counts.values())
        total += sign * (counts.get("0", 0) - counts.get("1", 0)) / n
    return total / len(results)
