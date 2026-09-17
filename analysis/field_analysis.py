import numpy as np

from src.pauli import pauli_x, pauli_z
from src.operators import operator_on_site


def calculate_ground_state(h, J=1.0, number_of_spins=2):

    X = pauli_x()
    Z = pauli_z()

    X1 = operator_on_site(
        X,
        site=0,
        number_of_spins=number_of_spins
    )

    X2 = operator_on_site(
        X,
        site=1,
        number_of_spins=number_of_spins
    )

    Z1 = operator_on_site(
        Z,
        site=0,
        number_of_spins=number_of_spins
    )

    Z2 = operator_on_site(
        Z,
        site=1,
        number_of_spins=number_of_spins
    )

    # Hamiltonian
    H = -J * (Z1 @ Z2) - h * (X1 + X2)

    # Diagonalize Hamiltonian
    eigenvalues, eigenvectors = np.linalg.eigh(H)

    # Ground state
    ground_state = eigenvectors[:, 0]
    ground_energy = eigenvalues[0]

    # Observables
    correlation = np.vdot(
        ground_state,
        (Z1 @ Z2) @ ground_state
    ).real

    transverse_magnetization = np.vdot(
        ground_state,
        (X1 + X2) @ ground_state
    ).real

    return (
        ground_energy,
        correlation,
        transverse_magnetization
    )


def main():

    import matplotlib.pyplot as plt

    h_values = np.linspace(0, 2, 21)

    energies = []
    correlations = []
    magnetizations = []

    print(
        "h       E0          <Z1Z2>      <X1+X2>"
    )

    print("-" * 50)

    for h in h_values:

        energy, correlation, magnetization = (
            calculate_ground_state(h)
        )

        energies.append(energy)
        correlations.append(correlation)
        magnetizations.append(magnetization)

        print(
            f"{h:4.2f}    "
            f"{energy:8.5f}    "
            f"{correlation:8.5f}    "
            f"{magnetization:8.5f}"
        )

    # Plot spin-spin correlation
    plt.figure()

    plt.plot(
        h_values,
        correlations,
        marker="o"
    )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"$\langle Z_1 Z_2 \rangle$")
    plt.title("Spin-Spin Correlation vs Transverse Field")

    plt.grid(True)
    plt.tight_layout()

    plt.show()

    # Plot transverse magnetization
    plt.figure()

    plt.plot(
        h_values,
        magnetizations,
        marker="o"
    )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"$\langle X_1 + X_2 \rangle$")
    plt.title("Transverse Magnetization vs Transverse Field")

    plt.grid(True)
    plt.tight_layout()

    plt.show()

        # Plot ground-state energy
    plt.figure()

    plt.plot(
        h_values,
        energies,
        marker="o"
    )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"$E_0$")
    plt.title("Ground-State Energy vs Transverse Field")

    plt.grid(True)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
