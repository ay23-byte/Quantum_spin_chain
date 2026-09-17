import numpy as np


def expectation_value(state, operator):
    """
    Calculate <psi|O|psi>.
    """

    return np.vdot(
        state,
        operator @ state
    ).real


def local_magnetization_x(
    state,
    number_of_spins
):
    """
    Calculate <X_i> directly from the wavefunction.

    No large operator matrices are constructed.
    """

    dimension = len(state)

    values = []

    indices = np.arange(dimension)

    for site in range(number_of_spins):

        bit_position = number_of_spins - 1 - site

        bit = 1 << bit_position

        flipped_indices = indices ^ bit

        value = np.vdot(
            state,
            state[flipped_indices]
        ).real

        values.append(value)

    return np.array(values)


def local_magnetization_z(
    state,
    number_of_spins
):
    """
    Calculate <Z_i> directly.
    """

    dimension = len(state)

    indices = np.arange(dimension)

    values = []

    probabilities = np.abs(state) ** 2

    for site in range(number_of_spins):

        bit_position = number_of_spins - 1 - site

        bits = (
            (indices >> bit_position) & 1
        )

        z_values = 1 - 2 * bits

        value = np.sum(
            probabilities * z_values
        )

        values.append(value)

    return np.array(values)


def nearest_neighbor_correlation_z(
    state,
    number_of_spins
):
    """
    Calculate <Z_i Z_(i+1)> directly.
    """

    dimension = len(state)

    indices = np.arange(dimension)

    probabilities = np.abs(state) ** 2

    correlations = []

    for site in range(number_of_spins - 1):

        bit1_position = (
            number_of_spins - 1 - site
        )

        bit2_position = (
            number_of_spins - 1 - (site + 1)
        )

        bits1 = (
            (indices >> bit1_position) & 1
        )

        bits2 = (
            (indices >> bit2_position) & 1
        )

        z1 = 1 - 2 * bits1
        z2 = 1 - 2 * bits2

        correlation = np.sum(
            probabilities * z1 * z2
        )

        correlations.append(correlation)

    return np.array(correlations)