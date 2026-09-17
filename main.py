import numpy as np

from src.hamiltonian import transverse_field_ising_hamiltonian
from src.solver import ground_state, lowest_eigenvalues, energy_gap
from src.observables import (
    local_magnetization_x,
    local_magnetization_z,
    nearest_neighbor_correlation_z,
)
from src.correlations import (
    zz_correlation_matrix,
    correlation_function,
    structure_factor,
)


def print_header(title):
    """Print a formatted section header."""
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_model_information(number_of_spins, J, h):
    """Print information about the simulated model."""

    dimension = 2 ** number_of_spins

    print_header("1D TRANSVERSE-FIELD ISING MODEL")

    print(f"Number of spins       : {number_of_spins}")
    print(f"Exchange coupling J   : {J}")
    print(f"Transverse field h    : {h}")
    print(f"Hilbert-space dimension: {dimension}")

    print()
    print("Hamiltonian:")
    print("H = -J Σ Z_i Z_(i+1) - h Σ X_i")


def solve_model(number_of_spins, J, h):
    """
    Construct the Hamiltonian and calculate the ground state.
    """

    print_header("BUILDING HAMILTONIAN")

    H = transverse_field_ising_hamiltonian(
        number_of_spins=number_of_spins,
        J=J,
        h=h,
    )

    print(f"Hamiltonian shape: {H.shape}")

    print()
    print("Hamiltonian constructed successfully.")

    # Ground state
    E0, ground_state_vector = ground_state(H)

    # Lowest two states
    eigenvalues, eigenvectors = lowest_eigenvalues(
        H,
        number_of_states=2,
    )

    # Energy gap
    gap = energy_gap(H)

    return (
        H,
        E0,
        ground_state_vector,
        eigenvalues,
        eigenvectors,
        gap,
    )


def print_energy_results(E0, eigenvalues, gap):
    """Print energy information."""

    print_header("ENERGY SPECTRUM")

    print(f"Ground-state energy E0 : {E0:.10f}")

    print()
    print("Lowest eigenvalues:")

    for i, energy in enumerate(eigenvalues):
        print(f"E{i} = {energy:.10f}")

    print()
    print(f"Energy gap Δ = E1 - E0 : {gap:.10f}")


def print_ground_state(ground_state_vector, number_of_spins):
    """Print the ground-state wavefunction."""

    print_header("GROUND-STATE WAVEFUNCTION")

    dimension = 2 ** number_of_spins

    for state_index in range(dimension):

        # Convert integer into binary representation
        binary_state = format(
            state_index,
            f"0{number_of_spins}b"
        )

        # Convert computational basis notation
        spin_state = binary_state.replace("0", "↑")
        spin_state = spin_state.replace("1", "↓")

        amplitude = ground_state_vector[state_index]

        # Only print meaningful amplitudes
        if abs(amplitude) > 1e-10:
            print(
                f"|{spin_state}> : "
                f"{amplitude.real:+.8f}"
                f"{amplitude.imag:+.8f}i"
            )


def print_normalization(ground_state_vector):
    """Check normalization of the quantum state."""

    norm = np.vdot(
        ground_state_vector,
        ground_state_vector
    ).real

    print()
    print(f"State normalization <ψ|ψ> = {norm:.12f}")


def print_magnetization(
    ground_state_vector,
    number_of_spins
):
    """Calculate and print local magnetization."""

    print_header("LOCAL MAGNETIZATION")

    magnetization_x = local_magnetization_x(
        ground_state_vector,
        number_of_spins
    )

    magnetization_z = local_magnetization_z(
        ground_state_vector,
        number_of_spins
    )

    print("<X_i>:")

    for i, value in enumerate(magnetization_x):
        print(f"Spin {i + 1}: {value:.8f}")

    print()
    print("<Z_i>:")

    for i, value in enumerate(magnetization_z):
        print(f"Spin {i + 1}: {value:.8f}")

    print()

    average_x = np.mean(magnetization_x)
    average_z = np.mean(magnetization_z)

    print(f"Average <X> = {average_x:.8f}")
    print(f"Average <Z> = {average_z:.8f}")


def print_correlations(
    ground_state_vector,
    number_of_spins
):
    """Calculate and print spin correlations."""

    print_header("SPIN CORRELATIONS")

    correlation_matrix = zz_correlation_matrix(
        ground_state_vector,
        number_of_spins
    )

    nearest_correlations = nearest_neighbor_correlation_z(
        ground_state_vector,
        number_of_spins
    )

    print("<Z_i Z_j> correlation matrix:")
    print()

    print(
        np.array2string(
            correlation_matrix,
            precision=6,
            suppress_small=True
        )
    )

    print()
    print("Nearest-neighbor <Z_i Z_(i+1)>:")

    for i, value in enumerate(nearest_correlations):
        print(
            f"Spins {i + 1}-{i + 2}: "
            f"{value:.8f}"
        )

    print()

    average_correlation = np.mean(
        nearest_correlations
    )

    print(
        "Average nearest-neighbor correlation = "
        f"{average_correlation:.8f}"
    )


def print_correlation_function(
    ground_state_vector,
    number_of_spins
):
    """Calculate and print the real-space correlation function."""

    print_header("REAL-SPACE CORRELATION FUNCTION")

    distances, correlations = correlation_function(
        ground_state_vector,
        number_of_spins
    )

    print("r        C(r)")
    print("-" * 25)

    for r, value in zip(distances, correlations):
        print(
            f"{r:<8d}"
            f"{value:.8f}"
        )


def print_structure_factor(
    ground_state_vector,
    number_of_spins
):
    """Calculate the static structure factor."""

    print_header("STATIC STRUCTURE FACTOR")

    q_values = np.linspace(
        0,
        np.pi,
        9
    )

    print("q/pi       S(q)")
    print("-" * 25)

    structure_values = []

    for q in q_values:

        value = structure_factor(
            ground_state_vector,
            number_of_spins,
            q
        )

        structure_values.append(value)

        print(
            f"{q / np.pi:<10.4f}"
            f"{value:.8f}"
        )

    # Locate numerical maximum
    maximum_index = np.argmax(
        structure_values
    )

    q_peak = q_values[maximum_index]
    s_peak = structure_values[maximum_index]

    print()
    print(
        f"Peak approximately at q/pi = "
        f"{q_peak / np.pi:.4f}"
    )

    print(
        f"S(q_peak) = {s_peak:.8f}"
    )


def main():

    # ============================================================
    # MODEL PARAMETERS
    # ============================================================

    number_of_spins = 4

    J = 1.0

    h = 0.5

    # ============================================================
    # MODEL INFORMATION
    # ============================================================

    print_model_information(
        number_of_spins,
        J,
        h
    )

    # ============================================================
    # SOLVE HAMILTONIAN
    # ============================================================

    (
        H,
        E0,
        ground_state_vector,
        eigenvalues,
        eigenvectors,
        gap,
    ) = solve_model(
        number_of_spins,
        J,
        h
    )

    # ============================================================
    # ENERGY RESULTS
    # ============================================================

    print_energy_results(
        E0,
        eigenvalues,
        gap
    )

    # ============================================================
    # GROUND STATE
    # ============================================================

    print_ground_state(
        ground_state_vector,
        number_of_spins
    )

    print_normalization(
        ground_state_vector
    )

    # ============================================================
    # MAGNETIZATION
    # ============================================================

    print_magnetization(
        ground_state_vector,
        number_of_spins
    )

    # ============================================================
    # CORRELATIONS
    # ============================================================

    print_correlations(
        ground_state_vector,
        number_of_spins
    )

    # ============================================================
    # CORRELATION FUNCTION
    # ============================================================

    print_correlation_function(
        ground_state_vector,
        number_of_spins
    )

    # ============================================================
    # STRUCTURE FACTOR
    # ============================================================

    print_structure_factor(
        ground_state_vector,
        number_of_spins
    )

    # ============================================================
    # FINAL MESSAGE
    # ============================================================

    print_header("SIMULATION COMPLETE")

    print("All calculations completed successfully.")
    print()
    print("Model:")
    print("1D Transverse-Field Ising Chain")
    print()
    print("Main quantities calculated:")
    print("  ✓ Ground-state energy")
    print("  ✓ Energy gap")
    print("  ✓ Ground-state wavefunction")
    print("  ✓ Magnetization <X_i>")
    print("  ✓ Magnetization <Z_i>")
    print("  ✓ Z-Z correlation matrix")
    print("  ✓ Correlation function")
    print("  ✓ Static structure factor")


if __name__ == "__main__":
    main()