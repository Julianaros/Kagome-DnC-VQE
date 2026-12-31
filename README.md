# QIntern 2026: Variational Quantum Eigensolvers for the Kagome Antiferromagnet

Research internship project on the spin-1/2 antiferromagnetic Heisenberg model on the Kagome lattice (KAFH), advised by Prof. Muhammad Ahsan. It builds on the paper *Utility-scale Experimental Quantum Computation with Hardware Efficient Ansätze and Calibrated Hamiltonian* ([ACM Trans. Quantum Comput. 7, 4, Article 25, 2026](https://doi.org/10.1145/3815786)), which calibrates the Hamiltonian to compensate for a simple ansatz. Here the Hamiltonian is never modified ($J = 1$ on every bond) and every gate preserves the total spin.

| Task | Question | Result |
|---|---|---|
| [1. Heisenberg-gate layers](1_Task/) | Can symmetric gates replace the calibration? | 0.52% energy error on 19 sites, with $\langle S^2\rangle = 0.75$ at every depth |
| [2. Divide and conquer](2_Task/) | Can the lattice be split, optimized in parts and rejoined with symmetric gates? | 1.64% with 24 junction parameters |
| [3. Entanglement recovery](3_Task/) | Does preparing a fragment before joining it lower that error? | No. Enlarging the junctions does: 0.94% with 84 parameters |
| [4. Dummy-triangle insertion](4_Task/) | Does a cluster with an inserted triangle reconstruct the original one? | Proved: the energy always, the state up to one doublet |
| [5. Trace-projection trade](5_Task/) | Can six dummy qubits prepare a spin liquid on the original 19 sites? | The exact 25-site state has an error of 16.3% if they are traced out and 1.0% if they are projected (probability 0.153) |

## The 19-site cluster

All errors are relative to exact diagonalization, $E_{19} = -29.146168$.

| State | Parameters optimized at once | Energy error |
|---|---|---|
| Static dimers | 0 | 7.36% |
| Divide and conquer, junctions on the cut bonds (Task 2) | 24 | 1.64% |
| Divide and conquer, wide junctions (Task 3) | 84 | 0.938% |
| Single circuit, full ansatz (Task 1) | 120 | 0.80% |
| Product of exact fragments, partition with 4 cut bonds (Task 5) | 0 | 0.682% |
| Single circuit, two-phase optimization (Task 1) | 180 | 0.52% |

The product of exact fragments comes from diagonalization, not from a circuit.

## How the tasks connect

* *Task 1* sets the reference with a single circuit on the whole lattice.
* *Task 2* divides the problem and finds where the error goes: once the local states are exact, what remains is attributed to the interface.
* *Task 3* tests two ways to recover it. Preparing the fragment does not help; more gates around the cut do.
* *Task 4* moves from numerics to proofs. On chains of corner-sharing triangles the dimer picture behind the ansatz is exact, and a counting argument shows why it fails on the full lattice.
* *Task 5* applies those proofs to the 19-site cluster. Tracing the dummy qubits is deterministic, but an exact result allows at most one bit of entanglement with them. Projecting them gives a pure state, at the price of a success probability. None of the preparation routes tested reaches the quality of that projected state.

## Conventions

* $H = \sum_{(i,j)} (X_iX_j + Y_iY_j + Z_iZ_j)$ with $J = 1$. A singlet bond has energy -3 and a triplet +1.
* An even number of sites has a singlet ground state ($\langle S^2\rangle = 0$) in the clusters studied, and an odd number a doublet ($\langle S^2\rangle = 0.75$).
* Fidelities are projections onto the whole degenerate ground space.

## Repository structure

Each task folder has its notebook with saved outputs, a Python module, `results/` (stored optima and exact references), `figures/` and a README. Later tasks import the modules of the earlier ones through relative paths, so the folder layout has to stay as it is.

[`Talk/`](Talk/) contains the slides of my talk about this project at Qiskit Fall Fest 2026 (in Spanish).

The download is about 100 MB, most of it two exact 25-site states in `5_Task/results/`.

## Reproducing

The notebooks were run with Python 3.12 and qiskit 2.3, except that of Task 4, run with Python 3.13 and qiskit 2.5. The self-tests below also pass with the newer versions.

```bash
pip install "qiskit>=2.0" qiskit-aer numpy scipy networkx matplotlib pylatexenc jupyter

# Self-tests of the modules of Tasks 3, 4 and 5 (about 20 s, 5 s and 2 min)
cd 3_Task && python kagome_er.py
cd ../4_Task && python kagome_delta.py
cd ../5_Task && python kagome_trade.py
```

Run each notebook from its own folder. Those of Tasks 2 to 5 load the stored results; the README of each task gives the times.
