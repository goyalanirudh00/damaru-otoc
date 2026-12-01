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
"""
from itertools import product

from qiskit import QuantumCircuit

from .tardis_circuit import Gate, echo_circuit

_GATES = {"rx": "rx", "ry": "ry", "rz": "rz", "rxx": "rxx", "ryy": "ryy", "rzz": "rzz"}


def add_gates(qc: QuantumCircuit, gates: list[Gate]) -> None:
    for g in gates:
        if g.angle == 0.0:
            continue                                   # e.g. the poke in a no-poke run
        getattr(qc, _GATES[g.kind])(g.angle, *g.qubits)


def start_circuit(gates: list[Gate], N: int, probe: int, sign: int, bits: tuple[int, ...]) -> QuantumCircuit:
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
    add_gates(qc, gates)
    qc.barrier()
    qc.h(probe)                                        # x-basis readout: outcome 0 means +1
    qc.measure(probe, 0)
    return qc


def all_starts(D, protocol, spins, phi: float, t_s: float, *, poke: bool = True) -> list[tuple[int, QuantumCircuit]]:
    """[(start sign, circuit)] for every starting state: 2 x 2^(N-1) circuits."""
    if protocol.get("probe_op", "x") != "x":
        raise NotImplementedError("hardware readout is built for probe_op: x")
    N = len(spins)
    probe = [s["name"] for s in spins].index(protocol["probe"])
    proto = protocol if poke else {**protocol, "poke_angle": 0.0}
    gates = echo_circuit(D, proto, spins, phi, t_s)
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
