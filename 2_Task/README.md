# Task 2: Divide-and-Conquer VQE with Symmetric Junctions

[`DnC_VQE_Kagome.ipynb`](DnC_VQE_Kagome.ipynb) splits the 19-site cluster of Task 1 into two regions, optimizes each one separately, freezes the circuits and rejoins them by optimizing only the gates on the interface.

This is the strategy of Sec. 4 of the paper, whose junctions are $R_y$ rotations and break the spin symmetry. Here the singlet preparations, the local layers and the junctions all preserve the total spin, so $\langle S^2\rangle = 0.75$ in every 19-site run.

## Results

| 19 sites | Junction parameters | Energy error |
|---|---|---|
| Frozen regions, no junctions | 0 | 5.47% |
| Local VQE states and junctions | 24 | 3.56% (3.43% with more iterations) |
| Exact local circuit (14 parameters) and junctions | 24 | 1.64% |
| Control: exact local states from diagonalization | 24 | 1.71% |

For reference, the single circuit of Task 1 reaches 0.80% with 120 parameters and 0.52% with 180.

* *The partition.* Region 1 has 11 sites and 14 bonds (a doublet), region 2 has 8 sites and 10 bonds (a singlet), and 6 bonds join them. The dimer cover of region 2 is its exact ground state, so it needs no layers and no parameters.
* *Where the error comes from.* In the first pipeline, 1.82 of the 3.56 points belong to the interface and 1.74 to the local VQE of region 1. Moving the unpaired spin to site 0 makes that region exact with 14 parameters and removes the local part.
* *The start is a stationary point.* The junction gradient vanishes at zero angles ($10^{-15}$), so every optimization needs random starts. Task 3 proves why.
* *A reduced Hamiltonian is enough.* Optimizing on the 21 of 30 bonds next to the junctions gives the same error as the full Hamiltonian (3.556% against 3.559%).
* *26 sites.* Both regions are doublets, and a plain product of them keeps half of its weight in the wrong spin sector. They have to be joined through the Clebsch-Gordan singlet. The pipeline runs on $2^{26}$ amplitudes with $\langle S^2\rangle = 0$, but two layers of junctions gain only 0.0033 in energy, and the state ends 0.24% above the bound set by two exact separate regions.

*Scope.* The floor of 1.6% to 1.8% is what 5 seeds find with 4 layers on the cut bonds, not a bound. The 26-site run uses 2 seeds and has no exact reference energy.

## Files

* `kagome_dc.py`: partition and its check, exact references, frozen states, junction optimizer without sparse matrices (`RecombinationVQE`), reduced Hamiltonian, 26-site recombination and circuit drawings.
* `results/`: exact references and optima.
* `figures/`: partition, errors, interface bonds and entropy, circuits.

The module imports `../1_Task/`.

## Reproducing

Same environment as Task 1. Seeds are fixed.

With `results/` in place the notebook runs in minutes. From scratch, §1 to §8 take 1.5 to 2.5 h and §9 up to 3 h more, mostly for the 26-site run; the long cells save after each depth and resume where they stopped. The 19-site diagonalization needs 2 to 3 GB of RAM and the 26-site junctions about 4 GB (the cell stops if less than 4.5 GB are free).
