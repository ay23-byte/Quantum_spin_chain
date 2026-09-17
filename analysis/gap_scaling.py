import numpy as np
import matplotlib.pyplot as plt

from src.hamiltonian import transverse_field_ising_hamiltonian


def calculate_gap(number_of_spins, h, J=1.0):

    H = transverse_field_ising_hamiltonian(
        number_of_spins,
        J=J,
        h=h
    )

    eigenvalues = np.linalg.eigvalsh(H)

    return eigenvalues[1] - eigenvalues[0]


def main():

    system_sizes = [4, 6, 8, 10]

    field_values = [0.3, 0.5, 0.7, 1.0]

    plt.figure()

    for h in field_values:

        gaps = []

        for N in system_sizes:

            gap = calculate_gap(N, h)
            gaps.append(gap)

        plt.semilogy(
            system_sizes,
            gaps,
            marker="o",
            label=f"h = {h}"
        )

    plt.xlabel("Number of spins N")
    plt.ylabel(r"Energy gap $\Delta$")
    plt.title("Finite-Size Scaling of the Energy Gap")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()