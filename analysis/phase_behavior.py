import numpy as np
import matplotlib.pyplot as plt

from src.hamiltonian import transverse_field_ising_hamiltonian
from src.observables import (
    local_magnetization_x,
    local_magnetization_z,
    nearest_neighbor_correlation_z,
)


def analyze_system(number_of_spins, h, J=1.0):

    H = transverse_field_ising_hamiltonian(
        number_of_spins,
        J=J,
        h=h
    )

    eigenvalues, eigenvectors = np.linalg.eigh(H)

    ground_state = eigenvectors[:, 0]

    x_magnetization = local_magnetization_x(
        ground_state,
        number_of_spins
    )

    z_magnetization = local_magnetization_z(
        ground_state,
        number_of_spins
    )

    z_correlation = nearest_neighbor_correlation_z(
        ground_state,
        number_of_spins
    )

    return (
        eigenvalues[0],
        np.mean(x_magnetization),
        np.mean(z_magnetization),
        np.mean(z_correlation),
    )


def main():

    N = 10

    field_values = np.linspace(0.0, 2.0, 21)

    x_values = []
    z_values = []
    correlation_values = []

    print("\nPhase Behavior Analysis")
    print("=" * 70)
    print("N =", N)
    print("-" * 70)

    print("h        <X>          <Z>          <Zi Zi+1>")
    print("-" * 70)

    for h in field_values:

        energy, x_mag, z_mag, z_corr = analyze_system(N, h)

        x_values.append(x_mag)
        z_values.append(z_mag)
        correlation_values.append(z_corr)

        print(
            f"{h:4.2f}   "
            f"{x_mag:10.6f}   "
            f"{z_mag:10.6f}   "
            f"{z_corr:10.6f}"
        )

    # X magnetization
    plt.figure()

    plt.plot(
        field_values,
        x_values,
        marker="o"
    )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"Average $\langle X_i \rangle$")
    plt.title("X Magnetization vs Transverse Field")
    plt.grid(True)
    plt.tight_layout()

    plt.show()

    # Z magnetization
    plt.figure()

    plt.plot(
        field_values,
        z_values,
        marker="o"
    )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"Average $\langle Z_i \rangle$")
    plt.title("Z Magnetization vs Transverse Field")
    plt.grid(True)
    plt.tight_layout()

    plt.show()

    # Z correlation
    plt.figure()

    plt.plot(
        field_values,
        correlation_values,
        marker="o"
    )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"Average $\langle Z_i Z_{i+1} \rangle$")
    plt.title("Nearest-Neighbor Z Correlation")
    plt.grid(True)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()