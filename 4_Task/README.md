# Task 4: Dummy-Triangle Insertion, a Proof by Construction

[`Dummy_Triangle_KAFH.ipynb`](Dummy_Triangle_KAFH.ipynb) proves two claims about a cluster of corner-sharing triangles when an extra triangle is inserted at the shared corner.

*The assignment.* Take the triangles (0,1,2) and (0,22,24). Replace the shared site 0 by two sites, 0 and 0', joined by a dummy triangle with a new site 13. The modified cluster has the triangles (0,1,2), (0,13,0') and (0',22,24). Prove or refute:

1. In the optimal dimer arrangement, a dimer on 0 in (0,1,2) and a dimer on 0' in (0',22,24) are mutually exclusive.
2. The spin-liquid state and its energy can be reconstructed from the bond energies of (0,1,2) and (0',22,24), because 0' is a *variational copy* of 0.

Both are true. The energy is recovered without conditions; the state, up to one doublet known in closed form.

## Results

$A$, $B$ and $C$ are the triangles (0,1,2), (0,13,0') and (0',22,24), and $E_A$, $E_B$ and $E_C$ their energies.

| Statement | Content |
|---|---|
| Lemma 1 | A dimer on two sites of a triangle fixes its energy at -3, however the third site is entangled |
| Lemma 2 (claim 1) | Exactly 7 of the 27 choices of one bond per triangle are valid covers. The exclusion is equivalent to the existence of a cover |
| Theorem 1 (claim 2, energy) | $E_0 = -9$ with degeneracy 8, and every ground state has energy -3 on each triangle. Hence $E_A + E_C = -6$, the original ground energy |
| Proposition 3 (claim 2, copy) | An exact symmetry exchanges 0 and 0' |
| Theorem 4 (claim 2, copy) | Contracting the pair (13,0') with a singlet maps the 8 ground states onto the 6 original ones and loses exactly one doublet |
| Theorem 4b | The contraction is local, but no local operation on site 0 reverses it |
| Theorem 5 | Open chains of $n$ triangles have $E_0 = -3n$ for every $n$. Their degeneracy, $2(n+1)$, is verified for $n$ = 1 to 7 |
| Proposition 6 | The construction needs $2T \leq N$ ($T$ triangles, $N$ sites). The Kagome bulk has $2T = 4N/3$, so it cannot work there |

* *What is not reconstructed.* Single bond energies are not preserved one by one: over 200 random ground states the largest change in a bond is typically about 0.9 and reaches almost 1.9. The sum $E_A + E_C = -6$ holds in all of them.
* *No bond is counted twice* (§10, the advisor's follow-up question). Each original bond has exactly one image, so the energies simply add up.
* *Use in a variational calculation.* For any state, $(E_A + E_C) + 6 = (E + 9) - (E_B + 3)$, with $E$ the total energy. It is enough to monitor that the dummy triangle stays at $E_B = -3$.

*Scope.* The existence of a dimer cover is proved sufficient for these results, not necessary.

## Files

* `kagome_delta.py`: clusters and chains, exact ground spaces, dimer covers, symmetries, the contraction and its kernel, and self-test. It is named after the open $\Delta$ (sawtooth) chains that these clusters are.
* `results/`: ground spaces, chain counts and data of the addendum.
* `figures/`: clusters, the 7 covers, the lost doublet, chain counts and bond bookkeeping.

The module imports those of Tasks 1 to 3. `python kagome_delta.py` runs its 8 checks in a few seconds.

## Reproducing

Same environment as Task 1. Seeds are fixed. The notebook runs in seconds with `results/` in place and in about 1 minute from scratch. Its last cell asserts every number again.

With other library versions one `assert` of §10 can stop the run (seen with qiskit 2.5 and numpy 2.5). It requires a difference above 0.05 between two correlations of a random ground state, and that state depends on the basis that the linear-algebra library returns for the degenerate level. The results do not depend on it.
