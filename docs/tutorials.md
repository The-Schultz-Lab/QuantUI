# Tutorials

Six notebooks in [`notebooks/tutorials/`](https://github.com/The-Schultz-Lab/QuantUI/tree/main/notebooks/tutorials). No PySCF experience needed; each takes about 15–35 minutes to work through, and the calculations themselves are small. The notebooks are not in the PyPI package — clone the repository to use them.

| # | Notebook | Topic |
| --- | --- | --- |
| 01 | [`01_first_calculation.ipynb`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/01_first_calculation.ipynb) | First RHF calculation on water |
| 02 | [`02_basis_set_study.ipynb`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/02_basis_set_study.ipynb) | STO-3G vs 6-31G vs 6-31G* vs cc-pVDZ |
| 03 | [`03_multiplicity_radicals.ipynb`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/03_multiplicity_radicals.ipynb) | Radicals and UHF |
| 04 | [`04_charged_species.ipynb`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/04_charged_species.ipynb) | Ions |
| 05 | [`05_comparing_results.ipynb`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/05_comparing_results.ipynb) | Comparing saved results |
| 06 | [`06_crystals_band_structures.ipynb`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/06_crystals_band_structures.ipynb) | Crystals with Quantum ESPRESSO: bands, DOS, gaps, lattice constants (needs [the QE install](periodic.md#install)) |

After [installing from a source checkout](installation.md):

```bash
jupyter lab notebooks/tutorials/01_first_calculation.ipynb
```
