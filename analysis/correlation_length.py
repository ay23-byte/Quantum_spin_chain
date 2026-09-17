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


def calculate_z_correlation(
    state,
    number_of_spins,
    distance
):
    """
    Calculate the average Z-Z correlation
    between spins separated by 'distance'.

    C(r) = average <Z_i Z_(i+r)>
    """

    probabilities = np.abs(state) ** 2

    dimension = 2 ** number_of_spins

    indices = np.arange(dimension)

    correlations = []

    for site in range(
        number_of_spins - distance
    ):

        position_1 = (
            number_of_spins - 1 - site
        )

        position_2 = (
            number_of_spins
            - 1
            - (site + distance)
        )

        bits_1 = (
            (indices >> position_1) & 1
        )

        bits_2 = (
            (indices >> position_2) & 1
        )

        z_1 = 1 - 2 * bits_1
        z_2 = 1 - 2 * bits_2

        correlation = np.sum(
            probabilities
            * z_1
            * z_2
        )

        correlations.append(
            correlation
        )

    return np.mean(correlations)


def calculate_correlation_function(
    number_of_spins,
    h,
    J=1.0
):
    """
    Calculate C(r) for all possible distances.
    """

    state = calculate_ground_state(
        number_of_spins,
        h,
        J
    )

    distances = np.arange(
        1,
        number_of_spins
    )

    correlations = []

    for distance in distances:

        correlation = calculate_z_correlation(
            state,
            number_of_spins,
            distance
        )

        correlations.append(
            correlation
        )

    return (
        distances,
        np.array(correlations)
    )


def estimate_correlation_length(
    distances,
    correlations
):
    """
    Estimate correlation length from
    exponential decay:

        C(r) ~ exp(-r/xi)

    using a linear fit to log(C).
    """

    positive = correlations > 1e-10

    distances_fit = distances[positive]
    correlations_fit = correlations[positive]

    if len(distances_fit) < 2:
        return np.nan

    log_correlations = np.log(
        correlations_fit
    )

    slope, intercept = np.polyfit(
        distances_fit,
        log_correlations,
        1
    )

    if slope >= 0:
        return np.inf

    correlation_length = -1.0 / slope

    return correlation_length


def main():

    number_of_spins = 16

    field_values = [
        0.5,
        0.75,
        1.0,
        1.25,
        1.5
    ]

    print()
    print("=" * 75)
    print("CORRELATION LENGTH ANALYSIS")
    print("=" * 75)
    print()

    print(
        "h/J        estimated correlation length"
    )

    print("-" * 75)

    correlation_data = {}

    for h in field_values:

        distances, correlations = (
            calculate_correlation_function(
                number_of_spins,
                h
            )
        )

        correlation_length = (
            estimate_correlation_length(
                distances,
                correlations
            )
        )

        correlation_data[h] = (
            distances,
            correlations
        )

        print(
            f"{h:<11.2f}"
            f"{correlation_length:.6f}"
        )

    # ---------------------------------------------------------
    # Plot correlation functions
    # ---------------------------------------------------------

    plt.figure(figsize=(9, 6))

    for h in field_values:

        distances, correlations = (
            correlation_data[h]
        )

        plt.semilogy(
            distances,
            correlations,
            marker="o",
            markersize=4,
            label=rf"$h/J={h}$"
        )

    plt.xlabel(
        "Distance r"
    )

    plt.ylabel(
        r"$\langle Z_i Z_{i+r}\rangle$"
    )

    plt.title(
        "Spin Correlation Function"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "results/correlation_function.png",
        dpi=300,
        bbox_inches="tight"
    )

    print()
    print(
        "Figure saved to:"
    )

    print(
        "results/correlation_function.png"
    )

    plt.show()


if __name__ == "__main__":
    main()