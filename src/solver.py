import numpy as np
from scipy.sparse.linalg import eigsh


def ground_state(H):
    """
    Calculate the ground-state energy and eigenvector.

    Parameters
    ----------
    H : numpy.ndarray or scipy.sparse matrix
        Hamiltonian.

    Returns
    -------
    energy : float
        Ground-state energy.
    state : numpy.ndarray
        Normalized ground-state eigenvector.
    """

    # Dense Hamiltonian
    if isinstance(H, np.ndarray):
        eigenvalues, eigenvectors = np.linalg.eigh(H)

        energy = eigenvalues[0]
        state = eigenvectors[:, 0]

    # Sparse Hamiltonian
    else:
        eigenvalues, eigenvectors = eigsh(
            H,
            k=1,
            which="SA"
        )

        index = np.argmin(eigenvalues)

        energy = eigenvalues[index]
        state = eigenvectors[:, index]

    # Normalize explicitly
    state = state / np.linalg.norm(state)

    return float(energy), state


def lowest_eigenvalues(H, number_of_states=2):
    """
    Calculate the lowest few eigenvalues and eigenvectors.

    Parameters
    ----------
    H : numpy.ndarray or scipy.sparse matrix
        Hamiltonian.
    number_of_states : int
        Number of lowest-energy states required.

    Returns
    -------
    eigenvalues : numpy.ndarray
        Lowest eigenvalues in ascending order.
    eigenvectors : numpy.ndarray
        Corresponding eigenvectors.
    """

    dimension = H.shape[0]

    if number_of_states >= dimension:
        raise ValueError(
            "number_of_states must be smaller than the Hilbert-space dimension."
        )

    # Dense matrix
    if isinstance(H, np.ndarray):
        eigenvalues, eigenvectors = np.linalg.eigh(H)

        eigenvalues = eigenvalues[:number_of_states]
        eigenvectors = eigenvectors[:, :number_of_states]

    # Sparse matrix
    else:
        eigenvalues, eigenvectors = eigsh(
            H,
            k=number_of_states,
            which="SA"
        )

        order = np.argsort(eigenvalues)

        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

    return eigenvalues, eigenvectors


def energy_gap(H):
    """
    Calculate the gap between the first excited state and ground state.

    Δ = E1 - E0

    Returns
    -------
    gap : float
        Energy gap.
    """

    eigenvalues, _ = lowest_eigenvalues(H, number_of_states=2)

    return float(eigenvalues[1] - eigenvalues[0])