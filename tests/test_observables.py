import numpy as np

from src.hamiltonian import (
    transverse_field_ising_hamiltonian
)

from src.observables import (
    local_magnetization_x,
    local_magnetization_z,
    nearest_neighbor_correlation_z
)


def test_ground_state_normalization():

    H = transverse_field_ising_hamiltonian(
        4,
        J=1.0,
        h=0.5
    )

    eigenvalues, eigenvectors = np.linalg.eigh(H)

    ground_state = eigenvectors[:, 0]

    assert np.isclose(
        np.vdot(
            ground_state,
            ground_state
        ).real,
        1.0
    )


def test_magnetization_dimensions():

    N = 4

    H = transverse_field_ising_hamiltonian(
        N,
        J=1.0,
        h=0.5
    )

    _, eigenvectors = np.linalg.eigh(H)

    ground_state = eigenvectors[:, 0]

    mx = local_magnetization_x(
        ground_state,
        N
    )

    mz = local_magnetization_z(
        ground_state,
        N
    )

    assert len(mx) == N
    assert len(mz) == N


def test_correlation_dimensions():

    N = 4

    H = transverse_field_ising_hamiltonian(
        N,
        J=1.0,
        h=0.5
    )

    _, eigenvectors = np.linalg.eigh(H)

    ground_state = eigenvectors[:, 0]

    correlations = nearest_neighbor_correlation_z(
        ground_state,
        N
    )

    assert len(correlations) == N - 1