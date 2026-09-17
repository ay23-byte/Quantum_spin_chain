import numpy as np
from scipy.sparse import csr_matrix


def transverse_field_ising_hamiltonian(
    number_of_spins,
    J=1.0,
    h=0.5
):
    """
    Dense transverse-field Ising Hamiltonian.

    H = -J sum_i Z_i Z_{i+1} - h sum_i X_i

    Open boundary conditions.
    """

    dimension = 2 ** number_of_spins

    H = np.zeros(
        (dimension, dimension),
        dtype=float
    )

    for state in range(dimension):

        # Diagonal ZZ interaction
        interaction_energy = 0.0

        for site in range(number_of_spins - 1):

            bit1 = (state >> (number_of_spins - 1 - site)) & 1
            bit2 = (state >> (number_of_spins - 1 - (site + 1))) & 1

            z1 = 1 if bit1 == 0 else -1
            z2 = 1 if bit2 == 0 else -1

            interaction_energy += z1 * z2

        H[state, state] += -J * interaction_energy

        # Transverse field X_i
        for site in range(number_of_spins):

            bit_position = number_of_spins - 1 - site
            flipped_state = state ^ (1 << bit_position)

            H[flipped_state, state] += -h

    return H


def transverse_field_ising_hamiltonian_sparse(
    number_of_spins,
    J=1.0,
    h=0.5
):
    """
    Sparse transverse-field Ising Hamiltonian.

    H = -J sum_i Z_i Z_{i+1} - h sum_i X_i

    Open boundary conditions.

    Constructed directly in the computational basis.
    """

    dimension = 2 ** number_of_spins

    rows = []
    columns = []
    values = []

    for state in range(dimension):

        # -------------------------------------------------
        # Diagonal ZZ interaction
        # -------------------------------------------------

        interaction_energy = 0.0

        for site in range(number_of_spins - 1):

            bit1 = (
                state >> (number_of_spins - 1 - site)
            ) & 1

            bit2 = (
                state >> (number_of_spins - 1 - (site + 1))
            ) & 1

            z1 = 1 if bit1 == 0 else -1
            z2 = 1 if bit2 == 0 else -1

            interaction_energy += z1 * z2

        rows.append(state)
        columns.append(state)
        values.append(-J * interaction_energy)

        # -------------------------------------------------
        # Transverse field
        # -------------------------------------------------

        for site in range(number_of_spins):

            bit_position = number_of_spins - 1 - site

            flipped_state = state ^ (1 << bit_position)

            rows.append(flipped_state)
            columns.append(state)
            values.append(-h)

    H = csr_matrix(
        (values, (rows, columns)),
        shape=(dimension, dimension),
        dtype=float
    )

    return H