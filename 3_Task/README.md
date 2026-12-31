# Task 3: Entanglement Recovery for the Divide-and-Conquer VQE

[`ER_VQE_Kagome.ipynb`](ER_VQE_Kagome.ipynb) looks for the entanglement that Task 2 loses at the interface, where the error stopped at 1.64% with 24 junction parameters.

*The assignment*, in the advisor's words:

1. *"Use HVA to convert dimers to the spin-liquid like state for the lower fragment (fragment-2) and then recombine. I am sure the combination will be seamless i.e. Heisenberg gate."*
2. *"Entanglement Recovery: If necessary, modify Hamiltonian (not J→J') but by instead adding terms of next nearest neighbours (NNN) terms and you will see the non-local correlations will bring us closer to exact gs_energy."*

The idea was turned into three predictions before running anything: a prepared fragment breaks the stationary start, it lowers the 1.64%, and its match with the exact correlations predicts the final error better than its local energy does. All three failed, each for an identified reason. The recovery is possible, but at the interface.

## Results

| 19 sites | Parameters in the last stage | Energy error |
|---|---|---|
| A. Bare dimers (Task 2) | 24 | 1.638% |
| B. Fragment layers optimized together with the junctions | 44 | 1.624% (mean 2.04 ± 0.42%) |
| C. Fragment trained with NNN terms | 24 | 1.79% when training returns the dimers, 27% to 31% otherwise |
| D. Fragment fitted to the exact correlations | 24 | 6.7% to 8.8% |
| Deeper junctions on the cut bonds, 6 layers | 36 | 1.470% |
| Wide junctions, on the cut and the bonds next to it | 84 | 0.938% |

* *What the exact state looks like inside the fragment.* Its four dimers weaken, three of the six other nearest-neighbour bonds strengthen, and the NNN correlations stay almost zero. There is little NNN structure to train for.
* *The stationary start is protected by symmetry.* If one fragment is a singlet, zero junction angles are a stationary point of the energy, whatever its preparation. The notebook gives the proof.
* *NNN training switches itself off.* For $\lambda = J_2/J_1$ between -0.55 and +0.70 the dimer cover is already the lowest singlet state of the training Hamiltonian. Outside that window the result moves away from the target.
* *Matching correlations is not enough.* The final error follows the local energy paid ($r = 0.99$) better than the distance to the exact correlations ($r = 0.59$). The nine points are unevenly spread, so both coefficients are indicative.
* *Width works.* The wide junctions rebuild 37% of the entanglement across the cut (24% in A) and 41% of the interface energy (31% in A), with both local states frozen.
* *26 sites.* Wide junctions gain 28 times more energy than junctions on the cut bonds alone. They end 0.015% above the bound set by two exact separate regions, with $\langle S^2\rangle = 0$ to $10^{-12}$.

*Scope.* The theorem is exact; the other negative results are measured on this fragment and partition. The best wide junction rests on 3 seeds and the 26-site runs on 2.

## Files

* `kagome_er.py`: NNN geometry, training and fitting of the fragment, optimizer for mixed gate schedules, wide junctions, 26-site dimer cover and self-test.
* `results/`: targets, sweeps and optima.
* `figures/`: lattice, target profile, energy exchange, error comparisons and 26-site energies.

The module imports `../1_Task/` and `../2_Task/`. `python kagome_er.py` runs its 7 checks in about 20 s.

## Reproducing

Same environment as Task 1. Seeds are fixed.

With `results/` in place the notebook runs in minutes. From scratch, §1 to §3 take 3.5 to 4.5 h, and the 26-site runs of §4 take 1.5 to 2.5 h and need 4.5 GB of free RAM. The long cells save as they go and resume. If the 26-site results are missing, setting the environment variable `ER_SKIP_26Q` skips those runs.
