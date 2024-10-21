"""
Module providing Quantum Neural Network module.
"""
from collections.abc import Callable

from typing import Union
from typing import Optional
from typing import List

import pennylane as qml
from qjaxml.core.modules import QuantumModule
from qjaxml.qml.circ.ansatz import VariationalForm
from qjaxml.qml.circ.data_encoding import FeatureMap


class QuantumNeuralNetwork(QuantumModule):
    """
    Class representing Quantum Neural Network.

    Parameters
    ----------
    num_qubits : int
        Number of qubits in the quantum circuit.
    ansatz : Union[VariationalForm, List[VariationalForm]]
        The variational form or a list of variational forms to use
        in the circuit.
    feature_map : Optional[FeatureMap], optional
        The feature map to use for embedding classical data, by default None.
    num_layers : Optional[int]
        Number of layers in the quantum circuit, i.e. the number of the
        repetitions of the ansatz, by default 1.
    measurement_op : Optional[Callable]
        The measurement operation to apply on the quantum circuit,
        by default qml.PauliZ.
    num_measurements : Optional[int], optional
        The number of measurements to perform, by default 1.
    data_reuploading : Optional[bool], optional
        Whether to use data reuploading in the circuit, by default False.
    """
    def __init__(
        self,
        num_qubits: int,
        ansatz: Union[VariationalForm, List[VariationalForm]],
        feature_map: Optional[FeatureMap] = None,
        num_layers: Optional[int] = 1,
        measurement_op: Optional[Callable] = qml.PauliZ,
        num_measurements: Optional[int] = 1,
        data_reuploading: Optional[bool] = False
    ):
        super().__init__(
            num_qubits=num_qubits,
            ansatz=ansatz,
            feature_map=feature_map,
            num_layers=num_layers,
            measurement_op=measurement_op,
            num_measurements=num_measurements,
            data_reuploading=data_reuploading
        )
