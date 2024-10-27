"""
Pytests for ansatz.py module.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml

from qjaxml.qcirc.ansatz import Ansatz
from qjaxml.qcirc.ansatz import TwoLocal
from qjaxml.qcirc.ansatz import EfficientSU2
from qjaxml.qcirc.ansatz import TreeTensor

# pylint: disable=W0212


def test_ansatz_from_func():
    """Test the initialization of the Ansatz class."""
    n_qubits = 3
    num_params = 3
    reps = 2
    dev = qml.device("default.qubit", wires=n_qubits)

    def variational_form(params):
        qml.RX(params[0], wires=0)
        qml.RY(params[1], wires=1)
        qml.RZ(params[2], wires=2)

    ansatz = Ansatz(
        n_qubits=n_qubits,
        num_params=num_params,
        variational_form=variational_form,
        skip_last_rotations=True,
        reps=reps
    )

    # Apply the ansatz to a circuit
    @qml.qnode(dev)
    def circuit(params):
        ansatz.apply(params)
        return qml.expval(qml.PauliZ(0))

    result = circuit(jnp.array([0.01] * ansatz.num_params))

    assert ansatz.num_params == num_params * 2
    assert isinstance(result, jax.Array)


def test_ansatz_from_op_list():
    """Test the initialization of the Ansatz class."""
    n_qubits = 5
    op_tape = (
        ('RX', (0,)),
        ('CNOT', (0, 1)),
        ('RY', (1,)),
        ('CRZ', (0, 1)),
        ('RY', (3,)),
        ('RX', (1,)),
        ('CRX', (2, 4)),
        ('RX', (0,)),
        ('CRZ', (1, 3)),
        ('RX', (2,))
    )

    ansatz = Ansatz(
        n_qubits=n_qubits,
        variational_form=op_tape,
        skip_last_rotations=True
    )

    # Apply the ansatz to a circuit
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(params):
        ansatz.apply(params)
        return qml.expval(qml.PauliZ(0))

    result = circuit(jnp.array([0.01] * ansatz.num_params))

    assert isinstance(result, jax.Array)


def test_two_local():
    """Test TwoLocal ansatz."""
    n_qubits = 3
    params = np.random.randn(6)
    dev = qml.device('default.qubit', wires=n_qubits)

    two_local = TwoLocal(
        n_qubits=n_qubits,
        rotation_blocks='RY',
        controlled_gate='CZ',
        entanglement='linear',
        skip_last_rotations=False,
        reps=1
    )

    @qml.qnode(dev, interface='jax')
    def _qiml_circuit():
        two_local.apply(params=params)
        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    @qml.qnode(dev, interface='jax')
    def _reference_circuit():
        # First rotation layer
        qml.RY(params[0], wires=0)
        qml.RY(params[1], wires=1)
        qml.RY(params[2], wires=2)

        # Entanglement layer
        qml.CZ(wires=[0, 1])
        qml.CZ(wires=[1, 2])

        # Second rotation layer
        qml.RY(params[3], wires=0)
        qml.RY(params[4], wires=1)
        qml.RY(params[5], wires=2)

        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    # Assertions
    assert two_local.num_params == 6
    assert np.allclose(_qiml_circuit(), _reference_circuit())


def test_efficient_su2():
    """Test EfficentSU2 ansatz."""
    n_qubits = 3
    params = np.random.randn(12)
    dev = qml.device('default.qubit', wires=n_qubits)

    efficentsu2 = EfficientSU2(
        n_qubits=n_qubits,
        entanglement='circular',
        skip_last_rotations=False,
        reps=1
    )

    @qml.qnode(dev, interface='jax')
    def _qiml_circuit():
        efficentsu2.apply(params=params)
        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    @qml.qnode(dev, interface='jax')
    def _reference_circuit():
        # First rotation layer
        qml.RY(params[0], wires=0)
        qml.RY(params[1], wires=1)
        qml.RY(params[2], wires=2)
        qml.RX(params[3], wires=0)
        qml.RX(params[4], wires=1)
        qml.RX(params[5], wires=2)

        # Entanglement layer in circular pattern
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[2, 0])

        # Second rotation layer
        qml.RY(params[6], wires=0)
        qml.RY(params[7], wires=1)
        qml.RY(params[8], wires=2)
        qml.RX(params[9], wires=0)
        qml.RX(params[10], wires=1)
        qml.RX(params[11], wires=2)

        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    # Assertions
    assert efficentsu2.num_params == 12
    assert np.allclose(_qiml_circuit(), _reference_circuit())


def test_tree_tensor():
    """Test TreeTensor ansatz."""
    n_qubits = 4
    params = np.random.randn(7)
    dev = qml.device('default.qubit', wires=n_qubits)

    tree_tensor = TreeTensor(
        n_qubits=n_qubits,  controlled_gate='CNOT', reps=1)

    @qml.qnode(dev, interface='jax')
    def _qiml_circuit():
        tree_tensor.apply(params=params)
        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    @qml.qnode(dev, interface='jax')
    def _reference_circuit():
        # First rotation layer
        qml.RY(params[0], wires=0)
        qml.RY(params[1], wires=1)
        qml.RY(params[2], wires=2)
        qml.RY(params[3], wires=3)

        # First entalnglement layer
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[2, 3])

        # Second rotation layer
        qml.RY(params[4], wires=0)
        qml.RY(params[5], wires=2)

        # Last roatation and entanglement
        qml.CNOT(wires=[0, 2])
        qml.RY(params[6], wires=0)

        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    # Assertions
    assert tree_tensor.num_params == 7
    assert np.allclose(_qiml_circuit(), _reference_circuit())
