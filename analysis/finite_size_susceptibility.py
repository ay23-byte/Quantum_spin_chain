import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse.linalg import eigsh

from src.hamiltonian import (
    transverse_field_ising_hamiltonian_sparse
)

from src.observables import (
    local_magnetization_x
)


def calculate_x_magnetization(
    number_of_spins,
    h,
    J=1.0,
    initial_state=None
):
    """
    Calculate ground-state transverse magnetization.

    Uses sparse exact diagonalization.
    """

    H = transverse_field_ising_hamiltonian_sparse(
        number_of_spins,
        J=J,
        h=h
    )

    if initial_state is None:

        eigenvalues, eigenvectors = eigsh(
            H,
            k=1,
            which="SA",
            tol=1e-10
        )

    else:

        eigenvalues, eigenvectors = eigsh(
            H,
            k=1,
            which="SA",
            v0=initial_state,
            tol=1e-10
        )

    ground_state = eigenvectors[:, 0]

    x_values = local_magnetization_x(
        ground_state,
        number_of_spins
    )

    magnetization = np.mean(x_values)

    return magnetization, ground_state


def calculate_susceptibility(
    number_of_spins,
    field_values
):

    magnetizations = []

    previous_state = None

    print(
        f"\nCalculating N = {number_of_spins}"
    )

    for h in field_values:

        magnetization, ground_state = (
            calculate_x_magnetization(
                number_of_spins,
                h,
                initial_state=previous_state
            )
        )

        magnetizations.append(
            magnetization
        )

        previous_state = ground_state

        print(
            f"  h = {h:.3f}   "
            f"Mx = {magnetization:.6f}"
        )

    magnetizations = np.array(
        magnetizations
    )

    susceptibility = np.gradient(
        magnetizations,
        field_values
    )

    return (
        magnetizations,
        susceptibility
    )


def main():

    # Start with these.
    # We can add N=16 after confirming speed.
    system_sizes = [
        4,
        6,
        8,
        10,
        12,
        14,
        16
    ]

    field_values = np.linspace(
        0.3,
        1.2,
        91
    )

    peak_fields = []
    peak_susceptibilities = []

    susceptibility_data = {}

    print()
    print("=" * 70)
    print("OPTIMIZED FINITE-SIZE TRANSVERSE SUSCEPTIBILITY")
    print("=" * 70)
    print()

    print(
        "N        h_peak        chi_peak"
    )

    print("-" * 70)

    for N in system_sizes:

        magnetizations, susceptibility = (
            calculate_susceptibility(
                N,
                field_values
            )
        )

        susceptibility_data[N] = susceptibility

        peak_index = np.argmax(
            susceptibility
        )

        h_peak = field_values[
            peak_index
        ]

        chi_peak = susceptibility[
            peak_index
        ]

        peak_fields.append(
            h_peak
        )

        peak_susceptibilities.append(
            chi_peak
        )

        print(
            f"{N:<8}"
            f"{h_peak:<15.4f}"
            f"{chi_peak:<12.6f}"
        )

        print()

    # --------------------------------------------------
    # Plot 1: susceptibility curves
    # --------------------------------------------------

    plt.figure()

    for N in system_sizes:

        plt.plot(
            field_values,
            susceptibility_data[N],
            marker="o",
            markersize=3,
            label=f"N = {N}"
        )

    plt.xlabel(
        "Transverse field h"
    )

    plt.ylabel(
        r"$\chi_x = dM_x/dh$"
    )

    plt.title(
        "Finite-Size Transverse Susceptibility"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()

    # --------------------------------------------------
    # Plot 2: pseudo-critical field
    # --------------------------------------------------

    plt.figure()

    plt.plot(
        system_sizes,
        peak_fields,
        marker="o"
    )

    plt.axhline(
        1.0,
        linestyle="--",
        label=r"$h_c/J = 1$"
    )

    plt.xlabel(
        "Number of spins N"
    )

    plt.ylabel(
        r"$h_{\mathrm{peak}}$"
    )

    plt.title(
        "Finite-Size Shift of Susceptibility Peak"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()