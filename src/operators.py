import numpy as np


def operator_on_site(operator, site, number_of_spins):
    """
    Place a single-spin operator on one site
    of an N-spin Hilbert space.
    """

    if site < 0 or site >= number_of_spins:
        raise ValueError("Site index is out of range.")

    result = np.array([[1]], dtype=complex)
    identity = np.eye(2, dtype=complex)

    for i in range(number_of_spins):

        if i == site:
            result = np.kron(result, operator)

        else:
            result = np.kron(result, identity)

    return result


def two_site_interaction(operator1, operator2, site1, site2, number_of_spins):
    """
    Construct an operator acting on two different sites.
    """

    if site1 == site2:
        raise ValueError("site1 and site2 must be different.")

    if not (0 <= site1 < number_of_spins):
        raise ValueError("site1 is out of range.")

    if not (0 <= site2 < number_of_spins):
        raise ValueError("site2 is out of range.")

    identity = np.eye(2, dtype=complex)

    result = np.array([[1]], dtype=complex)

    for i in range(number_of_spins):

        if i == site1:
            result = np.kron(result, operator1)

        elif i == site2:
            result = np.kron(result, operator2)

        else:
            result = np.kron(result, identity)

    return result