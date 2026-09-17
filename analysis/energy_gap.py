import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse.linalg import eigsh

from src.hamiltonian import (
    transverse_field_ising_hamiltonian_sparse
)


def calculate_energy_gap(
    number_of_spins,
    h,
    J=1.0
):
    """
    Calculate the ground-state energy,
    first excited-state energy, and energy gap.

        Delta = E1 - E0
    """

    H = transverse_field_ising_hamiltonian_sparse(
        number_of_spins,
        J=J,
        h=h
    )

    eigenvalues, _ = eigsh(
        H,
        k=2,
        which="SA",
        tol=1e-10
    )

    eigenvalues = np.sort(eigenvalues)

    E0 = eigenvalues[0]
    E1 = eigenvalues[1]

    gap = E1 - E0

    return E0, E1, gap


def main():

    number_of_spins = 16

    field_values = np.linspace(
        0.0,
        2.0,
        101
    )

    gaps = []
    ground_energies = []
    excited_energies = []

    print()
    print("=" * 75)
    print("ENERGY GAP ANALYSIS")
    print("=" * 75)
    print()

    print(
        "h/J        E0            E1            Gap"
    )

    print("-" * 75)

    for h in field_values:

        E0, E1, gap = calculate_energy_gap(
            number_of_spins,
            h
        )

        ground_energies.append(E0)
        excited_energies.append(E1)
        gaps.append(gap)

        # Print selected points
        if abs(h * 10 - round(h * 10)) < 1e-10:

            print(
                f"{h:<11.2f}"
                f"{E0:<14.6f}"
                f"{E1:<14.6f}"
                f"{gap:.10e}"
            )

    gaps = np.array(gaps)

    # ---------------------------------------------------------
    # Find minimum gap
    # ---------------------------------------------------------

    minimum_index = np.argmin(gaps)

    minimum_field = field_values[
        minimum_index
    ]

    minimum_gap = gaps[
        minimum_index
    ]

    print()
    print("-" * 75)

    print(
        f"Minimum finite-size gap = "
        f"{minimum_gap:.8f}"
    )

    print(
        f"Field at minimum gap = "
        f"{minimum_field:.10e}"
    )

    # ---------------------------------------------------------
    # Plot energy gap
    # ---------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        field_values,
        gaps,
        linewidth=2
    )

    plt.xlabel(
        r"Transverse field $h/J$"
    )

    plt.ylabel(
        r"Energy gap $\Delta/J$"
    )

    plt.title(
        "Finite-Size Energy Gap"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "results/energy_gap.png",
        dpi=300,
        bbox_inches="tight"
    )

    print()
    print(
        "Figure saved to:"
    )

    print(
        "results/energy_gap.png"
    )

    plt.show()


if __name__ == "__main__":
    main()