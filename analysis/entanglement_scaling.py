import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse.linalg import eigsh

from src.hamiltonian import (
    transverse_field_ising_hamiltonian_sparse
)


def entanglement_entropy(state, number_of_spins):
    """
    Calculate the von Neumann entropy between
    the left and right halves of the chain.

    S = -sum(lambda_i log(lambda_i))

    lambda_i are the Schmidt probabilities.
    """

    left_spins = number_of_spins // 2
    right_spins = number_of_spins - left_spins

    left_dimension = 2 ** left_spins
    right_dimension = 2 ** right_spins

    # Reshape the ground-state vector
    psi_matrix = state.reshape(
        left_dimension,
        right_dimension
    )

    # Schmidt coefficients
    singular_values = np.linalg.svd(
        psi_matrix,
        compute_uv=False
    )

    # Schmidt probabilities
    probabilities = singular_values ** 2

    # Remove numerical noise
    probabilities = probabilities[
        probabilities > 1e-12
    ]

    # Normalize
    probabilities = (
        probabilities
        / np.sum(probabilities)
    )

    # Von Neumann entropy
    entropy = -np.sum(
        probabilities
        * np.log(probabilities)
    )

    return entropy


def calculate_entropy(
    number_of_spins,
    h,
    J=1.0
):

    H = transverse_field_ising_hamiltonian_sparse(
        number_of_spins,
        J=J,
        h=h
    )

    eigenvalues, eigenvectors = eigsh(
        H,
        k=1,
        which="SA",
        tol=1e-10
    )

    ground_state = eigenvectors[:, 0]

    entropy = entanglement_entropy(
        ground_state,
        number_of_spins
    )

    return entropy


def main():

    # ---------------------------------------------------------
    # System sizes
    # ---------------------------------------------------------

    system_sizes = [
        4,
        6,
        8,
        10,
        12,
        14,
        16
    ]

    # Fields to investigate
    field_values = [
        0.5,
        0.75,
        1.0,
        1.25,
        1.5
    ]

    # Store results
    entropy_data = {}

    print()
    print("=" * 75)
    print("ENTANGLEMENT ENTROPY FINITE-SIZE ANALYSIS")
    print("=" * 75)
    print()

    print(
        "N        "
        "S(h=0.5)   "
        "S(h=0.75)  "
        "S(h=1.0)   "
        "S(h=1.25)  "
        "S(h=1.5)"
    )

    print("-" * 75)

    # ---------------------------------------------------------
    # Calculate entropy
    # ---------------------------------------------------------

    for N in system_sizes:

        entropy_values = []

        for h in field_values:

            entropy = calculate_entropy(
                N,
                h
            )

            entropy_values.append(
                entropy
            )

        entropy_data[N] = np.array(
            entropy_values
        )

        print(
            f"{N:<9}"
            f"{entropy_values[0]:<11.6f}"
            f"{entropy_values[1]:<11.6f}"
            f"{entropy_values[2]:<11.6f}"
            f"{entropy_values[3]:<11.6f}"
            f"{entropy_values[4]:<11.6f}"
        )

    # ---------------------------------------------------------
    # Plot entropy versus system size
    # ---------------------------------------------------------

    plt.figure(figsize=(9, 6))

    for index, h in enumerate(field_values):

        entropy_values = [
            entropy_data[N][index]
            for N in system_sizes
        ]

        plt.plot(
            system_sizes,
            entropy_values,
            marker="o",
            label=rf"$h/J={h}$"
        )

    plt.xlabel(
        "Number of spins N"
    )

    plt.ylabel(
        "Half-chain entanglement entropy S"
    )

    plt.title(
        "Finite-Size Scaling of Ground-State Entanglement"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    plt.savefig(
        "results/entanglement_scaling.png",
        dpi=300,
        bbox_inches="tight"
    )

    print()
    print(
        "Figure saved to:"
    )

    print(
        "results/entanglement_scaling.png"
    )

    plt.show()


if __name__ == "__main__":
    main()