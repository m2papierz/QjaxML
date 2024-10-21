"""
Pytests for QuntumModule class.
"""
import pytest

import numpy as np
import pennylane as qml

from qjaxml.qml.circ.ansatz import TwoLocal
from qjaxml.qml.circ.ansatz import SimplifiedTwoDesign
from qjaxml.qml.circ.data_encoding import AngleEmbedding
from qjaxml.qml.circ.data_encoding import AmplitudeEmbedding

from qjaxml.core.modules import QuantumModule
from qjaxml.core.state import QuantumModuleState

# pylint: disable=W0212


def test_invalid_ansatz():
    """Test that passing an invalid ansatz."""
    with pytest.raises(TypeError):
        QuantumModule(
            num_qubits=3,
            ansatz=AngleEmbedding(3)
        )


def test_invalid_measurement_op():
    """Test that passing an invalid measurement operator."""
    with pytest.raises(ValueError):
        QuantumModule(
            num_qubits=3,
            ansatz=TwoLocal(3),
            measurement_op=lambda x: "X"
        )


def test_data_reuploading_with_amplitude_embedding():
    """Test enabling data reuploading with AmplitudeEmbedding."""
    with pytest.raises(ValueError):
        QuantumModule(
            num_qubits=3,
            ansatz=TwoLocal(3),
            feature_map=AmplitudeEmbedding(3),
            data_reuploading=True
        )


def test_data_reuploading_without_feature_map():
    """Test enabling data reuploading without a feature map."""
    with pytest.raises(ValueError):
        QuantumModule(
            num_qubits=3,
            ansatz=TwoLocal(3),
            data_reuploading=True
        )


def test_set_params_shape_for_simplified_two_design():
    """
    Test that parameter shapes are set correctly for
    SimplifiedTwoDesign ansatz.
    """
    module = QuantumModule(
        num_qubits=4,
        ansatz=SimplifiedTwoDesign(4, n_layers=2)
    )

    assert isinstance(module._ansatz, list)
    assert module.params_shape == [[(4,), (2, 3, 2)]]


def test_set_params_shape_for_multiple_ansatz():
    """
    Test that parameter shapes are set correctly for multiple
    ansatz layers.
    """
    module1 = QuantumModule(
        num_qubits=3, ansatz=[TwoLocal(3), TwoLocal(3)])
    module2 = QuantumModule(
        num_qubits=3, ansatz=TwoLocal(3), num_layers=3)

    assert module1._num_layers == 2
    assert module1.params_shape == (1, [(1, 6), (1, 6)])
    assert module2._num_layers == 3
    assert module2.params_shape == (1, [(1, 6), (1, 6), (1, 6)])


def test_quantum_circuit_with_data_reuploading():
    """Test quantum circuit with data reuploading enabled."""
    n_qubits = 3
    feature_map = AngleEmbedding(n_qubits)
    ansatz1, ansatz2 = TwoLocal(n_qubits), TwoLocal(n_qubits)
    dev = qml.device('default.qubit', wires=n_qubits)
    x = np.random.randn(n_qubits)

    # Instantiate the module
    module = QuantumModule(
        num_qubits=n_qubits,
        ansatz=[ansatz1, ansatz2],
        feature_map=feature_map,
        data_reuploading=True,
        num_measurements=n_qubits
    )

    # Initialize the module parameters
    q_params, _ = QuantumModuleState.init_parameters(
        module=module, random_seed=0)

    @qml.qnode(dev, interface='jax')
    def _qiml_circuit():
        module.quantum_circuit(x, q_params)
        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    @qml.qnode(dev, interface='jax')
    def _reference_circuit():
        feature_map.apply(x)
        ansatz1.apply(q_params[0])
        feature_map.apply(x)
        ansatz2.apply(q_params[1])
        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    assert np.allclose(_qiml_circuit(), _reference_circuit())
