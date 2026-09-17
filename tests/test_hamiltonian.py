import numpy as np

from src.hamiltonian import (
    transverse_field_ising_hamiltonian,
    transverse_field_ising_hamiltonian_sparse
)


def test_hamiltonian_dimension():
    N = 4

    H = transverse_field_ising_hamiltonian(
        N,
        J=1.0,
        h=0.5
    )

    assert H.shape == (16, 16)


def test_hamiltonian_is_hermitian():
    H = transverse_field_ising_hamiltonian(
        4,
        J=1.0,
        h=0.5
    )

    assert np.allclose(
        H,
        H.T.conj()
    )


def test_sparse_and_dense_hamiltonians_match():

    N = 4

    H_dense = transverse_field_ising_hamiltonian(
        N,
        J=1.0,
        h=0.5
    )

    H_sparse = transverse_field_ising_hamiltonian_sparse(
        N,
        J=1.0,
        h=0.5
    )

    assert np.allclose(
        H_dense,
        H_sparse.toarray()
    )