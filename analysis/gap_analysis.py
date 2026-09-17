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

    ground_energy = eigenvalues[0]
    first_excited_energy = eigenvalues[1]

    gap = first_excited_energy - ground_energy

    return ground_energy, first_excited_energy, gap


def main():

    system_sizes = [4, 6, 8, 10]

    field_values = np.linspace(0.0, 2.0, 21)

    print("\nEnergy Gap Analysis")
    print("=" * 70)

    for N in system_sizes:

        print(f"\nN = {N}")
        print("-" * 50)
        print("h        E0          E1          Gap")

        for h in field_values:

            E0, E1, gap = calculate_gap(N, h)

            print(
                f"{h:4.2f}   "
                f"{E0:10.6f}  "
                f"{E1:10.6f}  "
                f"{gap:10.6f}"
            )

    # Plot
    plt.figure()

    for N in system_sizes:

        gaps = []

        for h in field_values:

            _, _, gap = calculate_gap(N, h)

            gaps.append(gap)

        plt.plot(
            field_values,
            gaps,
            marker="o",
            label=f"N = {N}"
        )

    plt.xlabel("Transverse field h")
    plt.ylabel(r"Energy gap $\Delta = E_1-E_0$")
    plt.title("Energy Gap vs Transverse Field")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()