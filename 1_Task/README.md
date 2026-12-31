# Task 1: Layers of Heisenberg Gates toward a Quantum Spin Liquid

[`PoC_Heisenberg_layers_QSL.ipynb`](PoC_Heisenberg_layers_QSL.ipynb) tests whether an ansatz that respects the spin symmetry reaches the benchmark energy without calibrating the Hamiltonian.

The paper uses `RealAmplitudes`, a hardware-efficient ansatz, and compensates for its low expressiveness by raising $J$ to $J' \approx 2$ on the defect triangles. This task keeps $J = 1$ and changes the ansatz instead. The Hamiltonian Variational Ansatz (HVA) used here is made of Heisenberg (eSWAP) gates, $U_H(\theta) = e^{-i\theta(XX+YY+ZZ)/4}$, which commute with the total spin. Started from a product of singlets, it never leaves the correct spin sector.

## Results

| System | Ansatz | Energy error | $\langle S^2\rangle$ (exact value) |
|---|---|---|---|
| 19 sites | `RealAmplitudes`, baseline | 14.4% | 2.18 (0.75) |
| 19 sites | HVA, full sweep, 120 parameters | 0.80% | 0.75 (0.75) |
| 19 sites | HVA, two phases, 180 parameters | 0.52% | 0.75 (0.75) |
| 16 sites | HVA, 4 layers | 0.38% | 0 (0) |
| 12 sites | HVA, 6 layers | 0.01% | 0 (0) |

![Energy error of each method on a logarithmic scale](figures/poc_summary.png)

*Energy error of each method against exact diagonalization, all with* $J = 1$.

* *Two-phase optimization.* Explore with one shared angle per edge colour (30 parameters), copy the solution to one angle per bond (180 parameters, same state) and refine. This is the methodological contribution of the task: 0.52%, against 0.80% for the full sweep from scratch.
* *Analytic gradient.* The adjoint method gives the whole gradient at the cost of about 3 energy evaluations. With COBYLA the 19-site error stalled at 3.9%.
* *Correlations converge more slowly than the energy.* On 12 sites the fidelity is 0.998 and all pair correlations are reproduced with an RMS error of 0.005. On 19 sites the 0.52% state has 88% of the mean entanglement entropy of the ground state, but a fidelity of only 0.41 with the ground doublet.
* *Larger sizes.* Matrix product states (MPS) reach 26 and 47 sites. At 26 sites, without an analytic gradient, the optimization does not improve on static dimers. At 47 sites the notebook gives the analytic baseline and measures where the simulator stops being faithful.

*Scope.* The baseline was optimized with COBYLA and a small budget, and the paper reports about 7% for the same ansatz. The comparison of $\langle S^2\rangle$ is independent of the optimizer; that of the energies is not.

## Files

* `kagome_hva.py`: Heisenberg gate, $S^2$ operator, statevector engine, adjoint gradient, full, symmetric and two-phase sweeps, correlations and entropy.
* `kagome_mps.py`: generator of the lattice family (12 to 47 sites), MPS energies and symmetric sweep.
* `files/kagome_common.py`: earlier reproduction of the paper, used for the baseline. `files/reproduccion.ipynb` (in Spanish) contains that reproduction and a check of the gate decomposition.
* `results/`: optimal parameters of every sweep.
* `figures/`: summary figure and circuit drawings.

## Reproducing

Requires `qiskit>=2.0`, `qiskit-aer`, `numpy`, `scipy`, `networkx`, `matplotlib` and `pylatexenc`. Seeds are fixed.

A full run takes 3.5 to 4 h on a laptop with 8 GB of RAM; the 19-site cells use about 1 GB. The analysis of correlations and entanglement (§4.6) does not need the sweeps: run the first code cells of §1.5 and §2 and go to §4.6, which loads the optima from `results/`. Its fidelity cell also needs `import time`.
