# Talk: VQE on the Kagome Antiferromagnet

Slides of my talk at Qiskit Fall Fest 2026, Universidad Distrital Francisco José de Caldas (Bogotá, Colombia), with the results of Tasks 1 to 5. Original title: *Energía del estado fundamental del antiferromagneto de Heisenberg de espín 1/2 en la red de Kagome mediante VQE sin calibración hamiltoniana*. The slides are in Spanish.

| Document | PDF | Source |
|---|---|---|
| Talk | [main.pdf](main.pdf) | [main.tex](main.tex) |
| Editorial variant, shorter (about 25 min) | [main_editorial.pdf](main_editorial.pdf) | [main_editorial.tex](main_editorial.tex) |

## Files

* `kagome_patch.tex`, `kagome_nav.tex`: TikZ drawings of the lattice and the progress marker built on it.
* `figs/qintern/`: vector figures of `main.tex`, computed from the stored results of the tasks. The comments of `main.tex` give the data behind each one.
* `figs/*.png`: figures of `main_editorial.tex`, copied from the `figures/` folders of the tasks.
* `figs/Ahsan.jpg`, `Fig_Condensada/`: images by other authors, listed below.

## Building

Requires a full LaTeX distribution (for example TeX Live 2025) with the `metropolis` theme and `quantikz` 2.

```bash
latexmk -pdf main.tex
latexmk -pdf main_editorial.tex
```

For a PDF without step-by-step reveals, add `handout` to the class options.

## Third-party images

* `figs/Ahsan.jpg`: first page of M. Ahsan, *Utility-scale Experimental Quantum Computation with Hardware Efficient Ansätze and Calibrated Hamiltonian*, ACM Trans. Quantum Comput. 7, 4, Article 25 (2026), https://doi.org/10.1145/3815786, licensed under CC BY 4.0.
* `Fig_Condensada/more_different.jpg`: first page of P. W. Anderson, *More Is Different*, Science 177, 393 (1972).
* `Fig_Condensada/Philip.jpg`: photograph of P. W. Anderson.

Rights to the last two remain with their original owners.
