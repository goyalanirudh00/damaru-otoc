"""Translate a compiled echo circuit into IonQ's native gates, so IonQ's compiler leaves it alone.

IonQ optimises circuits written in its abstract gates. On our no-poke controls it can cancel the
forward half against the backward half, and the control then misses the gate noise it exists to
measure (seen on the Forte-1 noise model: controls of 32 to 104 CNOTs all scored 1.000). IonQ runs
circuits in native gates as written. Native gates for Forte-class machines, angles in turns:

    GPI(p)   = [[0, e^{-2 pi i p}], [e^{2 pi i p}, 0]]                a pi turn about an axis at angle p
    GPI2(p)  = [[1, -i e^{-2 pi i p}], [-i e^{2 pi i p}, 1]] / sqrt 2 a pi/2 turn about the same axis
    ZZ(t)    = exp(-i pi t Z(x)Z)

Input: a circuit in Qiskit's basis rz, sx, x, rzz (see to_native_basis). Z rotations are not
applied as gates: each qubit keeps a frame angle f, and an x-axis gate that comes after RZ(f)
equals the same gate about an axis turned by -f, followed by RZ(f). So rz only updates the frame,
sx becomes GPI2(-f / 2 pi), x becomes GPI(-f / 2 pi), and ZZ (which commutes with RZ) passes
through. The frames left at the end are Z rotations just before a Z-basis measurement, which do
not change the result, so they are dropped.
"""
import math

import numpy as np

NATIVE_BASIS = ["rz", "sx", "x", "rzz"]


def to_native_basis(qc):
    from qiskit import transpile
    return transpile(qc, basis_gates=NATIVE_BASIS, optimization_level=1, seed_transpiler=0)


def _turns(rad: float) -> float:
    return (rad / (2 * math.pi)) % 1.0


def to_native(qc) -> list[dict]:
    """[gate dicts] in IonQ's circuit format; qubit numbers as in the Qiskit circuit."""
    frame = [0.0] * qc.num_qubits
    out = []
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name in ("barrier", "measure"):
            continue
        if name == "rz":
            frame[qs[0]] += float(inst.operation.params[0])
        elif name in ("sx", "x"):
            q = qs[0]
            out.append({"gate": "gpi2" if name == "sx" else "gpi", "target": q, "phase": _turns(-frame[q])})
        elif name == "rzz":
            a = float(inst.operation.params[0])                 # Qiskit RZZ(a) = exp(-i a/2 ZZ) = ZZ(a / 2 pi)
            t = a / (2 * math.pi)
            if t < 0:                                           # ZZ(-t) = X1 ZZ(t) X1: keep angles positive
                q = qs[0]
                flip = {"gate": "gpi", "target": q, "phase": _turns(-frame[q])}
                out += [flip, {"gate": "zz", "targets": qs, "angle": -t}, dict(flip)]
            else:
                out.append({"gate": "zz", "targets": qs, "angle": t})
        else:
            raise ValueError(f"gate {name!r} is not in {NATIVE_BASIS}; run to_native_basis first")
    return out


def native_unitary(gates: list[dict], n: int) -> np.ndarray:
    """The circuit's matrix from the gate definitions above, Qiskit ordering (qubit 0 = lowest bit)."""
    def one(m, q):
        out = np.eye(1)
        for k in reversed(range(n)):
            out = np.kron(out, m if k == q else np.eye(2))
        return out
    Z = np.diag([1.0, -1.0])
    U = np.eye(2**n, dtype=complex)
    for g in gates:
        if g["gate"] in ("gpi", "gpi2"):
            e = np.exp(2j * np.pi * g["phase"])
            m = (np.array([[0, 1 / e], [e, 0]]) if g["gate"] == "gpi"
                 else np.array([[1, -1j / e], [-1j * e, 1]]) / math.sqrt(2))
            U = one(m, g["target"]) @ U
        else:
            a, b = g["targets"]
            zz = np.diag(one(Z, a) @ one(Z, b)).real
            U = np.diag(np.exp(-1j * np.pi * g["angle"] * zz)) @ U
    return U


def to_qasm3(gates: list[dict], n: int) -> str:
    """OpenQASM 3 text naming IonQ's native gates; qBraid's converter turns it into a native
    IonQ program (gateset "native")."""
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{n}] c;"]
    for g in gates:
        if g["gate"] in ("gpi", "gpi2"):
            lines.append(f"{g['gate']}({g['phase']!r}) q[{g['target']}];")
        else:
            a, b = g["targets"]
            lines.append(f"zz({g['angle']!r}) q[{a}], q[{b}];")
    lines.append("c = measure q;")
    return "\n".join(lines)
