import numpy as np
import matplotlib.pyplot as plt

from src.hamiltonian import (
    transverse_field_ising_hamiltonian
)


def entanglement_entropy(state, number_of_spins):
    """
    Calculate the von Neumann entanglement entropy
    between the left and right halves of the chain.

    S = -sum(lambda_i log(lambda_i))

    where lambda_i are eigenvalues of the reduced
    density matrix.
    """

    # Split chain into two subsystems
    left_spins = number_of_spins // 2
    right_spins = number_of_spins - left_spins

    left_dimension = 2 ** left_spins
    right_dimension = 2 ** right_spins

    # Reshape state vector into bipartite matrix
    psi_matrix = state.reshape(
        left_dimension,
        right_dimension
    )

    # Schmidt coefficients
    singular_values = np.linalg.svd(
        psi_matrix,
        compute_uv=False
    )

    # Probabilities = Schmidt coefficients squared
    probabilities = singular_values ** 2

    # Remove numerical zeros
    probabilities = probabilities[
        probabilities > 1e-12
    ]

    # Von Neumann entropy
    entropy = -np.sum(
        probabilities * np.log(probabilities)
    )

    return entropy


def calculate_ground_state_entropy(
    number_of_spins,
    field_values,
    J=1.0
):

    entropies = []

    for h in field_values:

        H = transverse_field_ising_hamiltonian(
            number_of_spins,
            J=J,
            h=h
        )

        eigenvalues, eigenvectors = np.linalg.eigh(H)

        ground_state = eigenvectors[:, 0]

        entropy = entanglement_entropy(
            ground_state,
            number_of_spins
        )

        entropies.append(entropy)

    return np.array(entropies)


def main():

    # ---------------------------------------------------------
    # Parameters
    # ---------------------------------------------------------

    number_of_spins = 10

    field_values = np.linspace(
        0.0,
        2.0,
        81
    )

    # ---------------------------------------------------------
    # Calculate entropy
    # ---------------------------------------------------------

    entropies = calculate_ground_state_entropy(
        number_of_spins,
        field_values
    )

    # ---------------------------------------------------------
    # Find maximum entropy
    # ---------------------------------------------------------

    maximum_index = np.argmax(entropies)

    maximum_field = field_values[
        maximum_index
    ]

    maximum_entropy = entropies[
        maximum_index
    ]

    print()
    print("=" * 70)
    print("GROUND-STATE ENTANGLEMENT ENTROPY")
    print("=" * 70)
    print()

    print(
        f"Number of spins = {number_of_spins}"
    )

    print(
        f"Maximum entropy = "
        f"{maximum_entropy:.6f}"
    )

    print(
        f"Field at maximum entropy = "
        f"{maximum_field:.4f}"
    )

    print()

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        field_values,
        entropies,
        marker="o",
        markersize=3
    )

    plt.axvline(
        1.0,
        linestyle="--",
        label=r"$h_c/J = 1$"
    )

    plt.scatter(
        [maximum_field],
        [maximum_entropy],
        marker="x",
        s=100,
        linewidth=2,
        label="Maximum entropy"
    )

    plt.xlabel(
        r"Transverse field $h/J$"
    )

    plt.ylabel(
        r"Entanglement entropy $S$"
    )

    plt.title(
        "Ground-State Entanglement Entropy"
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
        "results/entanglement_entropy.png",
        dpi=300,
        bbox_inches="tight"
    )

    print(
        "Figure saved to:"
    )

    print(
        "results/entanglement_entropy.png"
    )

    plt.show()


if __name__ == "__main__":
    main()