import numpy as np

from src.pauli import (
    pauli_x,
    pauli_y,
    pauli_z,
    identity
)


def test_pauli_x_squared():
    X = pauli_x()

    assert np.allclose(
        X @ X,
        identity()
    )


def test_pauli_y_squared():
    Y = pauli_y()

    assert np.allclose(
        Y @ Y,
        identity()
    )


def test_pauli_z_squared():
    Z = pauli_z()

    assert np.allclose(
        Z @ Z,
        identity()
    )


def test_pauli_dimensions():
    assert pauli_x().shape == (2, 2)
    assert pauli_y().shape == (2, 2)
    assert pauli_z().shape == (2, 2)