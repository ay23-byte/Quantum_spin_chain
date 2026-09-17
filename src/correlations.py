import numpy as np


def z_values_for_basis_states(number_of_spins):
    """
    Construct the Z eigenvalue of every spin for every computational-basis state.

    Returns
    -------
    z_values : numpy.ndarray
        Shape: (2**N, N)

        z_values[state, site] = +1 or -1
    """

    dimension = 2 ** number_of_spins

    states = np.arange(dimension)

    z_values = np.zeros(
        (dimension, number_of_spins),
        dtype=float
    )

    for site in range(number_of_spins):

        bit_position = number_of_spins - 1 - site

        bits = (
            states >> bit_position
        ) & 1

        z_values[:, site] = 1 - 2 * bits

    return z_values


def zz_correlation_matrix(state, number_of_spins):
    """
    Calculate the full Z-Z correlation matrix.

    C_ij = <Z_i Z_j>

    Parameters
    ----------
    state : numpy.ndarray
        Quantum state vector.
    number_of_spins : int
        Number of spins.

    Returns
    -------
    correlation_matrix : numpy.ndarray
        Matrix containing <Z_i Z_j>.
    """

    probabilities = np.abs(state) ** 2

    z_values = z_values_for_basis_states(number_of_spins)

    # Weighted basis-state average
    weighted_z = z_values * probabilities[:, None]

    correlation_matrix = z_values.T @ weighted_z

    return correlation_matrix


def nearest_neighbor_correlations(state, number_of_spins):
    """
    Calculate nearest-neighbor Z-Z correlations.

    Returns
    -------
    correlations : numpy.ndarray
        [<Z1 Z2>, <Z2 Z3>, ..., <Z_(N-1) Z_N>]
    """

    correlation_matrix = zz_correlation_matrix(
        state,
        number_of_spins
    )

    return np.array(
        [
            correlation_matrix[i, i + 1]
            for i in range(number_of_spins - 1)
        ]
    )


def average_nearest_neighbor_correlation(state, number_of_spins):
    """
    Calculate the average nearest-neighbor Z-Z correlation.
    """

    correlations = nearest_neighbor_correlations(
        state,
        number_of_spins
    )

    return float(np.mean(correlations))


def correlation_function(state, number_of_spins):
    """
    Calculate the spatial correlation function.

    C(r) = average_i <Z_i Z_(i+r)>

    Returns
    -------
    distances : numpy.ndarray
        Separation distances r.

    correlations : numpy.ndarray
        Average correlation at each distance.
    """

    correlation_matrix = zz_correlation_matrix(
        state,
        number_of_spins
    )

    distances = np.arange(number_of_spins)

    correlations = np.zeros(number_of_spins)

    for distance in distances:

        values = []

        for i in range(number_of_spins - distance):

            j = i + distance

            values.append(
                correlation_matrix[i, j]
            )

        correlations[distance] = np.mean(values)

    return distances, correlations


def structure_factor(state, number_of_spins, q):
    """
    Calculate the static Z-spin structure factor.

    S(q) = (1/N) sum_ij exp[iq(i-j)] <Z_i Z_j>

    Parameters
    ----------
    state : numpy.ndarray
        Ground-state wavefunction.

    number_of_spins : int
        Number of spins.

    q : float
        Momentum.

    Returns
    -------
    float
        Structure factor S(q).
    """

    correlation_matrix = zz_correlation_matrix(
        state,
        number_of_spins
    )

    total = 0.0 + 0.0j

    for i in range(number_of_spins):

        for j in range(number_of_spins):

            phase = np.exp(
                1j * q * (i - j)
            )

            total += (
                phase *
                correlation_matrix[i, j]
            )

    return float((total / number_of_spins).real)