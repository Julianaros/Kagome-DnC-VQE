# Task 5: The Trace-Projection Trade

[`Trade_Duality_KAFH.ipynb`](Trade_Duality_KAFH.ipynb) applies the dummy triangles of Task 4 to the 19-site cluster of Tasks 1 to 3.

*The assignment.* Insert three dummy triangles, that is, 6 dummy qubits and 25 sites in total. Prepare a spin-liquid state on the original sites (the *black* part), and trace the dummies out at the last step.

*Answer.* The black part can closely model the spin liquid, but only if the dummies are projected onto singlets, not if they are traced out.

## Results

The same exact ground state of the 25-site problem, read in two ways:

| | Dummies traced out | Dummies projected onto singlets |
|---|---|---|
| Energy error on the 19 sites | 16.3% | 1.015% |
| Success probability | 1 | 0.153 |
| Entanglement with the dummies | 4.45 bits | 0 (pure state) |
| Weight in the ground doublet | 0.14 | 0.907 |

* *The trace has a budget (Lemma B).* A traced readout with the exact energy carries at most $\log_2 d$ bits of entanglement with the dummies, with $d$ the degeneracy of the ground state: here, 1 bit. If it is also pure, the dummies are inert.
* *The projection has a price (Theorem P).* In the 7-site cluster of Task 4 the singlet has probability exactly 9/16. The three triplet outcomes (7/48 each) cannot be corrected afterwards.
* *That 1.015% describes a state, not a way to prepare it.* Junction gates change only the success probability (Lemma J). Teleporting exact fragments returns the energy of their product (5.08%). Minimizing the 25-site energy is the wrong objective: a state 12.48% above its minimum gives the exact black state (Proposition 9).
* *The advisor's product objective* (§11). Minimizing the product of the dummy-triangle energy and the black energy uses the wrong variable: the energy of the pair bond gives the probability, that of the triangle does not (Proposition 10). A corrected linear version gains only 0.004 of probability per point of energy error.
* *A better partition of the original problem.* There are five possible insertions, all of them the same graph. Two cut the 19 sites through 4 bonds instead of 6, and the product of their exact fragments has an error of 0.682% with no variational parameters, against 3.93% for the partition of Task 2.

*Open question.* Whether a general shallow circuit on 25 qubits, optimized directly on the projected energy, improves on a 19-qubit circuit of the same depth. It has not been tested.

## Files

* `kagome_trade.py`: insertions, product states, exact 25-site solver, traced and projected readouts, exact fractions, the checks of each theorem and self-test.
* `results/`: exact 25-site states for two insertions (42 MB each), trade curves, VQE runs and the scan of §11.
* `figures/`: the seven figures of the notebook.

The module imports those of Tasks 1 to 4. `python kagome_trade.py` runs its checks in about 2 minutes.

*Qubit layout.* Black sites keep their labels 0 to 18. Dummy pair $k$ (apex and primed copy) is $(19 + 2k, 20 + 2k)$ for $k$ = 0, 1, 2.

## Reproducing

Same environment as Task 1. Seeds are fixed.

With `results/` in place the notebook loads the heavy results. From scratch, each of the two exact 25-site states takes about 8 minutes and 4.2 GB of RAM, and the VQE runs of §10 about 6 h. The last cell repeats the 43 checks of the notebook.
