#!/usr/bin/env bash
# Five-minute live demo. Press Enter to move to the next step.
#
#     scripts/demo.sh
#
# 1. One spec file per molecule: what the fit varies, and the assumptions it prints.
# 2. Acetylene on IonQ's Forte-1 noise model, refitted from the saved counts (about 3 seconds).
# 3. Toluene fitted to the paper's measured data. It starts in the background as soon as the demo
#    starts (about 2 minutes), so it is usually finished by the time you get here.
#
# Needs the .venv from the README. No internet or qBraid account. Toluene plots go to
# plots/*_demo.png (not tracked); the IonQ step's tracked outputs are put back afterwards.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "No .venv found. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }

IONQ_TAG="acetylene_hw_device_ionq_ionq_sim_simulator_forte-1_native"
IONQ_PLOT="plots/qbraid_acetylene_hw_ionq_ionq_sim_simulator_forte-1_native.png"
IONQ_OUT=("data/${IONQ_TAG}_block.csv" "data/${IONQ_TAG}_trotter.csv" "$IONQ_PLOT")

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
pause() { printf '\n\033[2m[Enter for next step]\033[0m'; read -r _; }
show() { [ -n "${DEMO_NO_OPEN:-}" ] && { echo "  (plot: $*)"; return; }; if command -v open >/dev/null; then open "$@"; elif command -v xdg-open >/dev/null; then for f in "$@"; do xdg-open "$f" >/dev/null 2>&1 & done; else echo "  see: $*"; fi; }

# Put back the IonQ step's tracked outputs if they were unchanged before the demo.
restore=()
for f in "${IONQ_OUT[@]}"; do git diff --quiet -- "$f" 2>/dev/null && restore+=("$f"); done
LOG="$(mktemp)"
cleanup() {
  [ -n "${TOL_PID:-}" ] && kill "$TOL_PID" 2>/dev/null || true
  [ ${#restore[@]} -gt 0 ] && git checkout -q -- ${restore[@]+"${restore[@]}"} 2>/dev/null || true
  rm -f "$LOG"
}
trap cleanup EXIT

# Start the slow fit now so it runs while we talk.
"$PY" scripts/run_toluene.py --tag demo >"$LOG" 2>&1 &
TOL_PID=$!

bold "Molecular echolocation: reading a molecule's shape from its quantum echo"
echo "The loop: guess a shape -> pull between every pair of nuclei -> predict the echo -> compare with the lab -> adjust."
echo "(The toluene fit has started in the background; we'll come back to it.)"
pause

bold "1. One spec file per molecule: specs/toluene.yaml"
echo "What the fit varies: one distance, z_om, across toluene's ring, starting deliberately wrong at 2.40 Å."
echo
sed -n '/^fit:/,/^  scan:/p' specs/toluene.yaml | grep -v '^  #'
echo
echo "Inputs the paper doesn't settle are listed in the file, and every run prints them:"
echo
sed -n '/^assumptions:/,$p' specs/toluene.yaml | sed -E 's/.*flag: ([A-Za-z]+), note: "(.*)"}.*/  [\1] \2/' | grep '^  \['
pause

bold "2. Acetylene on IonQ's Forte-1 noise model, through qBraid"
echo "A real 3-nucleus molecule, hydrogens 3.329 Å apart. 10,000 shots per circuit; refitted here from the saved counts."
echo
"$PY" scripts/run_qbraid.py fit --spec specs/acetylene_hw.yaml --device ionq:ionq:sim:simulator \
  --noise-model forte-1 --native 2>&1 | grep -E "^(block|trotter)|d_hh" | sed 's/   -> .*//'
echo
echo "trotter is the circuit that scales: noise drags its raw signal down, and dividing by the"
echo "no-poke run (same circuit, far hydrogen left alone) brings it back. Both land near 3.329 Å."
show "$IONQ_PLOT"
pause

bold "3. Toluene, fitted to the paper's 45 measured echo points"
if kill -0 "$TOL_PID" 2>/dev/null; then
  printf "Still fitting (nine spins, simulated exactly about 70 times)"
  while kill -0 "$TOL_PID" 2>/dev/null; do printf '.'; sleep 2; done
  echo
fi
wait "$TOL_PID" || { echo "The toluene fit failed:"; tail -20 "$LOG"; exit 1; }
TOL_PID=
grep -E "z_om  =|loss =" "$LOG"
echo
echo "The paper's own fit: 2.47 ± 0.01 Å."
show plots/loss_vs_zom_demo.png plots/predicted_vs_demo.png
pause

bold "Next: acetylene on a real IonQ device. Code: github.com/goyalanirudh00/damaru-otoc"
