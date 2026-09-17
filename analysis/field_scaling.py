import numpy as np
import matplotlib.pyplot as plt

from src.hamiltonian import transverse_field_ising_hamiltonian
from src.observables import nearest_neighbor_correlation_z


def analyze_field(number_of_spins, h, J=1.0):
    H = transverse_field_ising_hamiltonian(
        number_of_spins,
        J=J,
        h=h
    )

    eigenvalues, eigenvectors = np.linalg.eigh(H)

    ground_energy = eigenvalues[0]
    ground_state = eigenvectors[:, 0]

    correlations = nearest_neighbor_correlation_z(
        ground_state,
        number_of_spins
    )

    average_correlation = np.mean(correlations)

    return ground_energy, average_correlation


def main():

    system_sizes = [4, 6, 8, 10]

    field_values = np.linspace(0.0, 2.0, 21)

    plt.figure()

    for N in system_sizes:

        correlations = []

        for h in field_values:

            energy, correlation = analyze_field(N, h)

            correlations.append(correlation)

        plt.plot(
            field_values,
            correlations,
            marker="o",
            label=f"N = {N}"
        )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"Average $\langle Z_i Z_{i+1} \rangle$")
    plt.title("Spin Correlation vs Transverse Field")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()