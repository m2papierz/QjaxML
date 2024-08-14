"""
Module providing QuantumDepthInfused module.
"""
from collections.abc import Callable

from typing import Union
from typing import Optional
from typing import List

import jax
import pennylane as qml

from qiml.core.modules import QuantumModule
from qiml.core.parameters import ModuleParams

from qiml.qml.circ.ansatz import VariationalForm
from qiml.qml.circ.data_encoding import FeatureMap
from qiml.qml.circ.data_encoding import AmplitudeEmbedding


class QuantumDepthInfused(QuantumModule):
    """
    Class representing Quantum Depth Infused module. It divides input Array
    by num_qubits size, and applies variational form recursively in serial.

    Parameters
    ----------
    num_qubits : int
    Number of qubits in the quantum circuit.
    in_features : int
        The number of input features to the network.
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
    data_reuploading : Optional[bool], optional
        Whether to use data reuploading in the circuit, by default False.
    """
    def __init__(
        self,
        num_qubits: int,
        in_features: int,
        ansatz: Union[VariationalForm, List[VariationalForm]],
        feature_map: Optional[FeatureMap] = None,
        num_layers: Optional[int] = 1,
        measurement_op: Optional[Callable] = qml.PauliZ,
        data_reuploading: Optional[bool] = False
    ):
        super().__init__(
            num_qubits=num_qubits,
            ansatz=ansatz,
            feature_map=feature_map,
            num_layers=num_layers,
            measurement_op=measurement_op,
            num_measurements=num_qubits,
            data_reuploading=data_reuploading
        )

        if isinstance(feature_map, AmplitudeEmbedding):
            raise AttributeError(
                "QuantumDepthInfused module cannot use AmplitudeEmbedding."
            )

        if in_features % num_qubits != 0:
            raise ValueError(
                f"Input shape {in_features} can't be divided on {num_qubits}."
            )

        self.qdi_layers = in_features // num_qubits
        self.params_shape = self._set_params_shape(
            depth=self.qdi_layers)

    def _variational_form(
        self,
        x_data: jax.Array,
        params: ModuleParams
    ) -> None:
        """
        Constructs the variational form for the given data and parameters.

        Parameters
        ----------
        x_data : jax.Array
            Input data to the quantum circuit.
        params : ModuleParams
            Parameters for the quantum circuit.
        """
        # Apply feature map
        if not self._data_reuploading:
            self._feature_map.apply(features=x_data)

        for i in range(len(self.params_shape)):
            if self._data_reuploading:
                self._feature_map.apply(features=x_data)

            # Apply ansatz
            if len(self._ansatz) > 1:
                self._ansatz[i].apply(params=params[i])
            else:
                self._ansatz[0].apply(params=params[i])

    def quantum_circuit(
        self,
        x_data: jax.Array,
        params: List[ModuleParams]
    ) -> None:
        """
        Constructs the quantum depth-infused circuit for the given
        data and parameters.

        Parameters
        ----------
        x_data : jax.Array
            Input data to the quantum circuit.
        params : List[ModuleParams]
            List of parameters for each qdi-layer in the quantum circuit.
        """
        for i in range(self.qdi_layers):
            # Get subset of data for single variational form
            x_data_i = x_data[
                ..., i * self._num_qubits: (i + 1) * self._num_qubits
            ]

            # Apply single variational form
            self._variational_form(
                x_data=x_data_i, params=params[i])
