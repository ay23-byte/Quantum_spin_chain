# 1D Quantum Spin Chain Simulator

A computational condensed-matter physics project studying the one-dimensional transverse-field Ising model using exact diagonalization.

## Model

The Hamiltonian is

H = -J sum_i Z_i Z_(i+1) - h sum_i X_i

with open boundary conditions. The Hilbert-space dimension is 2^N.

## Main analyses

- Ground-state energy
- Excitation gap
- Local transverse and longitudinal magnetization
- Nearest-neighbor spin correlations
- Susceptibility
- Finite-size scaling
- Half-chain entanglement entropy
- Real-space correlation function
- Correlation-length estimates
- Static spin structure factor

## Key numerical results

### Susceptibility finite-size scaling

The susceptibility was defined numerically as

chi_x = d M_x / dh.

The pseudo-critical peak shifted as:

| N | h_peak/J |
|---:|---:|
| 4 | 0.44 |
| 6 | 0.61 |
| 8 | 0.71 |
| 10 | 0.77 |
| 12 | 0.81 |
| 14 | 0.84 |
| 16 | 0.87 |

A linear fit of h_peak versus 1/N gave

h_c/J = 1.0013,

close to the known thermodynamic critical value h_c/J = 1 for this model.

This is an empirical finite-size extrapolation, not a direct proof of a thermodynamic phase transition.

### Energy gap

The excitation gap is

Delta = E1 - E0.

For N = 16 it is extremely small at low field and increases rapidly at larger field:

| h/J | Delta/J |
|---:|---:|
| 0.50 | 2.29e-5 |
| 0.70 | 3.39e-3 |
| 0.80 | 2.03e-2 |
| 0.90 | 7.75e-2 |
| 1.00 | 1.90e-1 |
| 1.50 | 1.08 |
| 2.00 | 2.06 |

The tiny low-field gap reflects near-degeneracy in the finite chain and should not be interpreted as a critical point.

### Magnetization and correlations

For N = 10:

| h/J | M_x | C_zz |
|---:|---:|---:|
| 0.00 | 0.000000 | 1.000000 |
| 0.50 | 0.313678 | 0.910790 |
| 1.00 | 0.732255 | 0.562104 |
| 2.00 | 0.941534 | 0.256516 |

As h increases, transverse magnetization increases while nearest-neighbor Z correlations decrease.

### Structure factor

The static structure factor is

S(q) = (1/N) sum_ij exp[i q(i-j)] <Z_i Z_j>.

For N = 16 the peak remained at q = 0:

| h/J | q_peak/pi | S(q_peak) |
|---:|---:|---:|
| 0.50 | 0 | 14.539 |
| 0.75 | 0 | 11.797 |
| 1.00 | 0 | 5.746 |
| 1.25 | 0 | 3.131 |
| 1.50 | 0 | 2.332 |

The q = 0 peak is consistent with ferromagnetic Z-spin correlations. Its magnitude decreases as the transverse field suppresses those correlations.

### Correlation length

For N = 16, exponential fits gave:

| h/J | estimated xi |
|---:|---:|
| 0.50 | 102.42 |
| 0.75 | 29.79 |
| 1.00 | 7.01 |
| 1.25 | 3.06 |
| 1.50 | 2.01 |

At low field, xi exceeds the system size, so those values should not be treated as accurately resolved thermodynamic correlation lengths.

### Entanglement

Half-chain von Neumann entropy was calculated from the Schmidt decomposition. For N = 16:

| h/J | S |
|---:|---:|
| 0.50 | 0.696037 |
| 0.75 | 0.693642 |
| 1.00 | 0.423409 |
| 1.25 | 0.227889 |
| 1.50 | 0.153473 |

Entanglement provides complementary information about ground-state quantum correlations but is not used alone to locate the critical point.

## Physical interpretation

The calculations are consistent with the standard 1D transverse-field Ising model:

- h/J < 1: low-field ferromagnetic regime
- h/J = 1: thermodynamic quantum critical point
- h/J > 1: high-field paramagnetic regime

For a finite chain there is no sharp thermodynamic phase transition. Instead, observables show finite-size crossovers. The susceptibility peak moves toward h/J = 1 with increasing N, while the gap, correlations, entanglement, and structure factor provide complementary information.

## Finite-size limitations

Exact diagonalization scales exponentially because the Hilbert-space dimension is 2^N. Therefore:

- Only finite chains can be treated directly.
- Susceptibility peaks are pseudo-critical.
- Very small gaps can approach numerical precision.
- Correlation lengths larger than N cannot be reliably resolved.
- Entanglement and correlation quantities depend on system size and boundary conditions.
- The thermodynamic limit is inferred from finite-size trends.

## Selected figures

| Finite-size analysis | Entanglement scaling |
| --- | --- |
| ![Finite-size scaling](results/finite_size_scaling.png) | ![Entanglement scaling](results/entanglement_scaling.png) |
| ![Energy gap](results/energy_gap.png) | ![Structure factor](results/structure_factor.png) |

## Run locally

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python main.py
python -m streamlit run app.py
```

The [analysis scripts](analysis/) and [notebooks](notebooks/) provide further experiments. The saved plots are in [results/](results/). The exact-diagonalization workload grows rapidly with chain length.

## Project structure

```text
quantum-spin-chain/
├── src/
│   ├── pauli.py
│   ├── operators.py
│   ├── hamiltonian.py
│   ├── solver.py
│   ├── observables.py
│   └── correlations.py
├── analysis/
│   ├── ground_state_analysis.py
│   ├── field_analysis.py
│   ├── correlation_analysis.py
│   ├── size_scaling.py
│   ├── field_scaling.py
│   ├── gap_analysis.py
│   ├── phase_behavior.py
│   ├── susceptibility_analysis.py
│   ├── finite_size_susceptibility.py
│   ├── finite_size_scaling.py
│   ├── entanglement_analysis.py
│   ├── entanglement_scaling.py
│   ├── correlation_length.py
│   └── structure_factor.py
├── notebooks/
├── tests/
├── results/
├── main.py
├── app.py
├── requirements.txt
└── README.md
```

## Skills demonstrated

Quantum mechanics, many-body Hilbert spaces, linear algebra, exact diagonalization, sparse numerical methods, finite-size scaling, quantum entanglement, spin correlations, momentum-space analysis, Python, NumPy, SciPy, and Matplotlib.
