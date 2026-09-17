import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse.linalg import eigsh

from src.hamiltonian import (
    transverse_field_ising_hamiltonian_sparse
)


def calculate_ground_state(
    number_of_spins,
    h,
    J=1.0
):
    """
    Calculate the ground state of the
    transverse-field Ising Hamiltonian.
    """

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

    return eigenvectors[:, 0]


def calculate_spin_correlation_matrix(
    state,
    number_of_spins
):
    """
    Calculate the equal-time Z-Z correlation matrix:

        C_ij = <Z_i Z_j>

    """

    dimension = 2 ** number_of_spins

    indices = np.arange(dimension)

    probabilities = np.abs(state) ** 2

    z_values = np.zeros(
        (number_of_spins, dimension)
    )

    for site in range(number_of_spins):

        bit_position = (
            number_of_spins - 1 - site
        )

        bits = (
            (indices >> bit_position) & 1
        )

        z_values[site] = 1 - 2 * bits

    correlation_matrix = np.zeros(
        (number_of_spins, number_of_spins)
    )

    for i in range(number_of_spins):

        for j in range(number_of_spins):

            correlation_matrix[i, j] = np.sum(
                probabilities
                * z_values[i]
                * z_values[j]
            )

    return correlation_matrix


def calculate_structure_factor(
    correlation_matrix
):
    """
    Calculate the static structure factor:

        S(q) = (1/N) sum_ij exp[iq(i-j)] <Zi Zj>

    """

    number_of_spins = (
        correlation_matrix.shape[0]
    )

    # Momentum values
    q_values = np.linspace(
        0,
        np.pi,
        200
    )

    structure_factor = []

    for q in q_values:

        total = 0.0 + 0.0j

        for i in range(number_of_spins):

            for j in range(number_of_spins):

                phase = np.exp(
                    1j * q * (i - j)
                )

                total += (
                    phase
                    * correlation_matrix[i, j]
                )

        value = (
            total.real
            / number_of_spins
        )

        structure_factor.append(
            value
        )

    return (
        q_values,
        np.array(structure_factor)
    )


def main():

    # ---------------------------------------------------------
    # Parameters
    # ---------------------------------------------------------

    number_of_spins = 16

    field_values = [
        0.5,
        0.75,
        1.0,
        1.25,
        1.5
    ]

    structure_factor_data = {}

    print()
    print("=" * 75)
    print("STRUCTURE FACTOR ANALYSIS")
    print("=" * 75)
    print()

    print(
        "N =", number_of_spins
    )

    print()

    print(
        "h/J        q_peak/pi       S(q_peak)"
    )

    print("-" * 75)

    # ---------------------------------------------------------
    # Calculate structure factors
    # ---------------------------------------------------------

    for h in field_values:

        state = calculate_ground_state(
            number_of_spins,
            h
        )

        correlation_matrix = (
            calculate_spin_correlation_matrix(
                state,
                number_of_spins
            )
        )

        q_values, structure_factor = (
            calculate_structure_factor(
                correlation_matrix
            )
        )

        structure_factor_data[h] = (
            q_values,
            structure_factor
        )

        # Find maximum
        peak_index = np.argmax(
            structure_factor
        )

        q_peak = q_values[
            peak_index
        ]

        peak_value = structure_factor[
            peak_index
        ]

        print(
            f"{h:<11.2f}"
            f"{q_peak / np.pi:<15.6f}"
            f"{peak_value:.6f}"
        )

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------

    plt.figure(figsize=(9, 6))

    for h in field_values:

        q_values, structure_factor = (
            structure_factor_data[h]
        )

        plt.plot(
            q_values / np.pi,
            structure_factor,
            linewidth=2,
            label=rf"$h/J={h}$"
        )

    plt.xlabel(
        r"Momentum $q/\pi$"
    )

    plt.ylabel(
        r"Structure factor $S(q)$"
    )

    plt.title(
        "Static Spin Structure Factor"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    # ---------------------------------------------------------
    # Save figure
    # ---------------------------------------------------------

    plt.savefig(
        "results/structure_factor.png",
        dpi=300,
        bbox_inches="tight"
    )

    print()
    print(
        "Figure saved to:"
    )

    print(
        "results/structure_factor.png"
    )

    plt.show()


if __name__ == "__main__":
    main()