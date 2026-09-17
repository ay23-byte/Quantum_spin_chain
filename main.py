import numpy as np

from src.hamiltonian import (
    transverse_field_ising_hamiltonian
)

from src.observables import (
    local_magnetization_x,
    local_magnetization_z,
    nearest_neighbor_correlation_z
)


def main():

    number_of_spins = 4

    J = 1.0
    h = 0.5

    # Construct Hamiltonian
    H = transverse_field_ising_hamiltonian(
        number_of_spins,
        J,
        h
    )

    # Diagonalize Hamiltonian
    eigenvalues, eigenvectors = np.linalg.eigh(H)

    ground_state = eigenvectors[:, 0]
    ground_energy = eigenvalues[0]

    print("Number of spins:")
    print(number_of_spins)

    print("\nHilbert-space dimension:")
    print(H.shape)

    print("\nGround-state energy:")
    print(ground_energy)

    # X magnetization
    magnetization_x = local_magnetization_x(
        ground_state,
        number_of_spins
    )

    print("\n<X_i> at each site:")

    for i, value in enumerate(magnetization_x):
        print(f"Spin {i + 1}: {value:.6f}")

    # Z magnetization
    magnetization_z = local_magnetization_z(
        ground_state,
        number_of_spins
    )

    print("\n<Z_i> at each site:")

    for i, value in enumerate(magnetization_z):
        print(f"Spin {i + 1}: {value:.6f}")

    # Nearest-neighbor correlation
    correlations = nearest_neighbor_correlation_z(
        ground_state,
        number_of_spins
    )

    print("\n<Z_i Z_(i+1)>:")

    for i, value in enumerate(correlations):
        print(
            f"Spins {i + 1}-{i + 2}: "
            f"{value:.6f}"
        )


if __name__ == "__main__":
    main()