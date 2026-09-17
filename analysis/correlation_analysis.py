import numpy as np
import matplotlib.pyplot as plt

from src.hamiltonian import (
    transverse_field_ising_hamiltonian
)

from src.observables import (
    nearest_neighbor_correlation_z
)


def main():

    number_of_spins = 4

    J = 1.0
    h = 0.5

    # Build Hamiltonian
    H = transverse_field_ising_hamiltonian(
        number_of_spins,
        J,
        h
    )

    # Ground state
    eigenvalues, eigenvectors = np.linalg.eigh(H)

    ground_state = eigenvectors[:, 0]

    # Calculate correlations
    correlations = nearest_neighbor_correlation_z(
        ground_state,
        number_of_spins
    )

    # Bond positions
    bonds = np.arange(
        1,
        number_of_spins
    )

    print("Nearest-neighbor correlations:")

    for i, value in enumerate(correlations):

        print(
            f"Bond {i + 1}-{i + 2}: "
            f"{value:.6f}"
        )

    # Plot
    plt.figure()

    plt.plot(
        bonds,
        correlations,
        marker="o"
    )

    plt.xlabel("Bond")
    plt.ylabel(r"$\langle Z_i Z_{i+1} \rangle$")
    plt.title("Nearest-Neighbor Spin Correlation")

    plt.xticks(bonds)

    plt.grid(True)

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()