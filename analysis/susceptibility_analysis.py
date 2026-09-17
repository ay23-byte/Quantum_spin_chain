import numpy as np
import matplotlib.pyplot as plt

from src.hamiltonian import transverse_field_ising_hamiltonian
from src.observables import local_magnetization_x


def calculate_x_magnetization(number_of_spins, h, J=1.0):

    H = transverse_field_ising_hamiltonian(
        number_of_spins,
        J=J,
        h=h
    )

    eigenvalues, eigenvectors = np.linalg.eigh(H)

    ground_state = eigenvectors[:, 0]

    x_values = local_magnetization_x(
        ground_state,
        number_of_spins
    )

    return np.mean(x_values)


def main():

    N = 10

    field_values = np.linspace(0.0, 2.0, 21)

    magnetizations = []

    for h in field_values:

        mx = calculate_x_magnetization(N, h)

        magnetizations.append(mx)

    magnetizations = np.array(magnetizations)

    # Numerical derivative
    susceptibility = np.gradient(
        magnetizations,
        field_values
    )

    print("\nTransverse Susceptibility Analysis")
    print("=" * 60)
    print(f"N = {N}")
    print("-" * 60)

    print("h        <X>          chi_x = d<X>/dh")
    print("-" * 60)

    for h, mx, chi in zip(
        field_values,
        magnetizations,
        susceptibility
    ):

        print(
            f"{h:4.2f}   "
            f"{mx:10.6f}   "
            f"{chi:10.6f}"
        )

    # Plot susceptibility
    plt.figure()

    plt.plot(
        field_values,
        susceptibility,
        marker="o"
    )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"$\chi_x = d\langle X\rangle/dh$")
    plt.title("Transverse Susceptibility")
    plt.grid(True)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()