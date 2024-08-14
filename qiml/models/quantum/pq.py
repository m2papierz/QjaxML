"""
Module providing ParallelQuantum module.
"""
from collections.abc import Callable

from typing import Union
from typing import Optional
from typing import List

import jax
import jax.numpy as jnp
import pennylane as qml

from qiml.core.modules import QuantumModule
from qiml.core.parameters import ModuleParams

from qiml.qml.circ.ansatz import VariationalForm
from qiml.qml.circ.data_encoding import FeatureMap
from qiml.qml.circ.data_encoding import AmplitudeEmbedding


class ParallelQuantum(QuantumModule):
    """
    Class representing Parallel Quantum module. It divides input Array
    by num_qubits size, and applies variational form recursively in parallel.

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
    num_measurements : Optional[int], optional
        The number of measurements to perform, by default 1.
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
                "ParallelQuantumNet module cannot use AmplitudeEmbedding."
            )

        if in_features % num_qubits != 0:
            raise ValueError(
                f"Input shape {in_features} can't be divided on {num_qubits}."
            )

        self.pqn_layers = in_features // num_qubits
        self.params_shape = self._set_params_shape(
            depth=self.pqn_layers)

    def forward_pass(
        self,
        params: List[ModuleParams],
        x: jax.Array,
        return_probs: Optional[bool] = False
    ) -> jax.Array:
        """
        Performs a forward pass through the Qauntum Parallel module.

        Parameters
        ----------
        params : List[ModuleParams]
            List of parameters for each pqn-layer in the quantum circuit.
        x : jax.Array
            Input data to the quantum model.
        return_probs : Optional[bool], by default False
            Whether to return probabilities instead of expectation values.

        Returns
        -------
        jax.Array
            Output of the quantum model.
        """
        # Define single quantum node
        @qml.qnode(device=self.device, interface="jax")
        def _q_node(_params, _x):
            self.quantum_circuit(params=_params, x_data=_x)

            if not return_probs:
                return [
                    qml.expval(self._measurement_op(i))
                    for i in range(self.num_measurements)
                ]
            else:
                return qml.probs(wires=range(self._num_qubits))

        # Initiate the array storing results from parallel nodes
        _n_layers = self.pqn_layers
        if return_probs:
            _res = jnp.zeros((_n_layers, 2 ** self._num_qubits))
        else:
            _res = jnp.zeros((_n_layers, x.shape[0], self.num_measurements))

        # Apply parallel nodes
        for i in range(self.pqn_layers):
            # Get subset of data for single node
            x_i = x[
                ..., i * self._num_qubits: (i + 1) * self._num_qubits
            ]

            # Add results from a single node
            _res = _res.at[i].set(
                jnp.array(_q_node(_params=params[i], _x=x_i)).T)

        return jnp.concatenate(_res, axis=0)

    def draw_circuit(
        self,
        params: ModuleParams,
        device_expansion: bool = False
    ) -> None:
        """
        Draws the quantum circuit.

        Parameters
        ----------
        params : ModuleParams
            Parameters for the quantum circuit.
        device_expansion : bool, optional
            Whether to use device expansion strategy, by default False.
        """
        # Initiate auxilary data
        aux_input = jnp.zeros(self._num_qubits)

        @qml.qnode(device=qml.device("default.qubit", self._num_qubits))
        def draw_q_node(data, params):
            self.quantum_circuit(data, params[0])
            return [
                qml.expval(self._measurement_op(i))
                for i in range(self.num_measurements)
            ]

        # Print the circuit drawing
        strategy = 'device' if device_expansion else 'gradient'
        print("Single circuit of Parallel Quantum module:")
        print(qml.draw(
            qnode=draw_q_node,
            expansion_strategy=strategy,
            show_matrices=False)(aux_input, params)
        )
