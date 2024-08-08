"""
Module providing classes representing classical, quantum and
hybrid models.
"""
from collections.abc import Callable

from typing import Union
from typing import Any
from typing import Optional
from typing import Tuple
from typing import List

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

import flax
import pennylane as qml

from qiml.core.parameters import ModuleParams
from qiml.core.parameters import BatchStats
# from qiml.core.parameters import QuantumParams
# from qiml.core.parameters import ClassicalUpdates
# from qiml.core.parameters import ModuleComponents

from qiml.qml.circ.ansatz import VariationalForm
from qiml.qml.circ.data_encoding import FeatureMap
from qiml.qml.circ.data_encoding import AmplitudeEmbedding
from qiml.qml.circ.ansatz import SimplifiedTwoDesign
from qiml.utils.logging import Logger

logger = Logger("modules.py")

# pylint: disable=W0221


@register_pytree_node_class
class ModuleType:
    """
    Class for different types of models.

    Attributes:
    ----------
    CLASSICAL : int
        Represents a classical model type.
    QUANTUM : int
        Represents a quantum model type.
    """
    CLASSICAL: int = 0
    QUANTUM: int = 1
    HYBRID: int = 2

    def tree_flatten(self):
        """
        Flatten the ModelType object into its constituent
        data and metadata.
        """
        return [], {
            'CLASSICAL': self.CLASSICAL,
            'QUANTUM': self.QUANTUM
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """
        Reconstructs the ModelType object into its constituent
        data and metadata.
        """
        return cls(*children, **aux_data)


class ClassicalModule:
    """
    Represents a classical model module.

    Attributes
    ----------
    module : flax.linen.Module
        The Flax module representing the neural network.
    batch_norm : bool
        Indicates whether batch normalization is used.
    params_shape : Tuple
        Shape of the model parameters.
    """
    def __init__(
        self,
        input_shape: Union[int, Tuple[int]],
        flax_module: flax.linen.Module,
        batch_norm: bool
    ) -> None:
        self.module = flax_module
        self.batch_norm = batch_norm
        self.params_shape = self._set_params_shape(
            input_shape=input_shape)

    @property
    def name(self):
        """Returns the name of the model class."""
        return self.__class__.__name__

    @property
    def module_type(self):
        """Returns the module type."""
        return ModuleType.CLASSICAL

    def _set_params_shape(
        self,
        input_shape: Union[int, Tuple[int]]
    ) -> Tuple[int]:
        """
        Determines the shape of the model parameters based
        on the input shape.

        Parameters
        ----------
        input_shape : Union[int, Tuple[int]]
            Shape of the input to the model.

        Returns
        -------
        Tuple[int]
            The shape of the model parameters.
        """
        if isinstance(input_shape, int):
            return (1, input_shape)
        elif not input_shape[0] == 1:
            return (1, *input_shape)
        else:
            return input_shape

    def forward_pass(
        self,
        params: ModuleParams,
        batch_stats: BatchStats,
        x: jax.Array,
        training: bool
    ) -> Tuple[jax.Array, Union[dict[str, Any], None]]:
        """
        Performs a forward pass through the model.

        Parameters
        ----------
        params : ModuleParams
            Parameters of the classical model.
        batch_stats : BatchStats
            Batch normalization statistics.
        x : jax.Array
            Input array to the model.
        training : bool
            Indicates whether the model is in training mode.

        Returns
        -------
        Tuple[jax.Array, Union[dict[str, Any], None]]
            The output of the model and optionally updated batch statistics.
        """
        updates = None

        if self.batch_norm:
            if training:
                c_out, updates = self.module.apply(
                    {
                        'params': params.as_list(),
                        'batch_stats': batch_stats.as_list()
                    },
                    x, train=training, mutable=['batch_stats'])
            else:
                c_out = self.module.apply(
                    {
                        'params': params.as_list(),
                        'batch_stats': batch_stats.as_list()
                    },
                    x, train=training, mutable=False)
        else:
            c_out = self.module.apply(
                {'params': params.as_list()}, x, train=training)

        return jnp.array(c_out), updates

    def __call__(
        self,
        params: ModuleParams,
        batch_stats: BatchStats,
        x: jax.Array,
        training: bool
    ):
        """
        Execute a forward pass through the model.
        """
        return self.forward_pass(
            params=params,
            batch_stats=batch_stats,
            x=x,
            training=training
        )


# class QuantumModule:
#     """
#     Represents a quantum model with configurable properties and methods for
#     constructing and simulating quantum circuits.

#     Attributes
#     ----------
#     num_qubits : int
#         Number of qubits in the quantum circuit.
#     ansatz : VariationalForm
#         The variational form (ansatz) used in the quantum circuit.
#     feature_map : Optional[FeatureMap]
#         Feature map for encoding data into the quantum circuit.
#     num_layers : int
#         Number of layers in the quantum circuit.
#     measurement_op : Callable
#         Measurement operation used in the quantum circuit.
#     num_measurements : int
#         Number of measurements to perform.
#     data_reuploading : bool
#         Whether to use data reuploading in the quantum circuit.
#     """
#     def __init__(
#         self,
#         num_qubits: int,
#         ansatz: Union[VariationalForm, List[VariationalForm]],
#         feature_map: Optional[FeatureMap] = None,
#         num_layers: Optional[int] = 1,
#         measurement_op: Optional[Callable] = qml.PauliZ,
#         num_measurements: Optional[int] = 1,
#         data_reuploading: Optional[bool] = False
#     ):
#         if not self._is_valid_measurement_op(measurement_op):
#             raise ValueError(
#                 "Invalid measurement operation provided."
#             )

#         if data_reuploading and isinstance(feature_map, AmplitudeEmbedding):
#             raise ValueError(
#                 "Data reuploading is not supported with AmplitudeEmbedding "
#                 "feature map."
#             )

#         if feature_map is None and data_reuploading:
#             raise ValueError(
#                 "Data reuploading requires a feature map to be provided."
#             )

#         if isinstance(ansatz, SimplifiedTwoDesign) and num_layers != 1:
#             logger.warning(
#                 "For SimplifiedTwoDesign the number of layers needs to "
#                 "be defined during the class instantiation. Setting the "
#                 "num_layers to 1."
#             )
#             num_layers = 1

#         if isinstance(ansatz, list):
#             if num_layers != 1:
#                 logger.warning(
#                     "If the list of ansatz is provided, the number of "
#                     "layers is defined by the number of ansatz in the list. "
#                     "Setting num_layers parameter to 1."
#                 )
#                 num_layers = 1
#             if any(isinstance(a, SimplifiedTwoDesign) for a in ansatz):
#                 logger.warning(
#                     "For SimplifiedTwoDesign the number of layers needs to "
#                     "be defined during the class instantiation, hence one "
#                     "cannot provide the list of SimplifiedTwoDesign ansatz. "
#                     "Setting ansatz to the first SimplifiedTwoDesign instance "
#                     "in the list."
#                 )
#                 ansatz = ansatz[0]

#         self._num_qubits = num_qubits
#         self._ansatz = ansatz
#         self._feature_map = feature_map
#         self._num_layers = num_layers
#         self._measurement_op = measurement_op
#         self._data_reuploading = data_reuploading

#         self.num_measurements = num_measurements
#         self.params_shape = self._set_params_shape()

#     @property
#     def name(self):
#         """Returns the name of the model class."""
#         return self.__class__.__name__

#     @property
#     def module_type(self):
#         """Returns the module type."""
#         return ModuleType.QUANTUM

#     @staticmethod
#     def _is_valid_measurement_op(
#         measurement_op: Callable
#     ) -> bool:
#         """
#         Checks if the given measurement operation is valid.

#         Parameters
#         ----------
#         measurement_op : Callable
#             The measurement operation to validate.

#         Returns
#         -------
#         bool
#             True if the measurement operation is valid, False otherwise.
#         """
#         return isinstance(measurement_op(0), qml.operation.Operation)

#     def _set_params_shape(self) -> List[Tuple[int]]:
#         """
#         Determines the shape of the module parameters for all ansatz.

#         Returns
#         -------
#         List[Tuple[int]]
#             The shape of the model parameters for all module ansatz.
#         """
#         if isinstance(self._ansatz, SimplifiedTwoDesign):
#             return [self._ansatz.num_params]

#         def _ansatz_params_shape(ansatz):
#             """Return tuple shape of ansatz parameters"""
#             if isinstance(ansatz.num_params, int):
#                 return (1, ansatz.num_params)
#             return (1, *ansatz.num_params)

#         params_shape = []
#         if isinstance(self._ansatz, list):
#             # Define shape of parameters per each ansatz
#             for ansatz in self._ansatz:
#                 params_shape.append(
#                     _ansatz_params_shape(ansatz))
#         else:
#             # Define shape of parameters per ansatz fpr each layer
#             for _ in range(self._num_layers):
#                 params_shape.append(
#                     _ansatz_params_shape(self._ansatz))
#         return params_shape

#     def quantum_circuit(
#         self,
#         x_data: jax.Array,
#         q_params: QuantumParams
#     ) -> None:
#         """
#         Constructs the quantum circuit for given data and parameters.

#         Parameters
#         ----------
#         x_data : jax.Array
#             Input data to the quantum circuit.
#         q_params : QuantumParams
#             Parameters for the quantum circuit.
#         """
#         num_layers = len(self.params_shape)

#         if not self._data_reuploading:
#             # Apply feature map just once
#             self._feature_map.apply(features=x_data)

#             # Apply ansatz according to number of layers
#             for i in range(num_layers):
#                 layer_params = q_params[f"Layer_{i}"]
#                 if isinstance(self._ansatz, list):
#                     self._ansatz[i].apply(params=layer_params)
#                 else:
#                     self._ansatz.apply(params=layer_params)
#                 qml.Barrier(only_visual=True)
#         else:
#             # Apply feature map and ansatz according to number
#             # of layers
#             for i in range(num_layers):
#                 layer_params = q_params[f"Layer_{i}"]
#                 self._feature_map.apply(features=x_data)
#                 if isinstance(self._ansatz, list):
#                     self._ansatz[i].apply(params=layer_params)
#                 else:
#                     self._ansatz.apply(params=layer_params)
#                 qml.Barrier(only_visual=True)

#     def draw_circuit(
#         self,
#         q_params: QuantumParams,
#         device_expansion: bool = False
#     ) -> None:
#         """
#         Draws the quantum circuit.

#         Parameters
#         ----------
#         q_params : QuantumParams
#             Parameters for the quantum circuit.
#         device_expansion : bool, optional
#             Whether to use device expansion strategy, by default False.
#         """
#         if isinstance(self._feature_map, AmplitudeEmbedding):
#             aux_input = jnp.zeros(2 ** self._num_qubits)
#         else:
#             aux_input = jnp.zeros(self._num_qubits)

#         @qml.qnode(device=qml.device("default.qubit", self._num_qubits))
#         def draw_q_node(data, params):
#             self.quantum_circuit(data, params)
#             return [
#                 qml.expval(self._measurement_op(i))
#                 for i in range(self.num_measurements)
#             ]

#         # Print the circuit drawing
#         strategy = 'device' if device_expansion else 'gradient'
#         print(qml.draw(
#             qnode=draw_q_node,
#             expansion_strategy=strategy,
#             show_matrices=False)(aux_input, q_params)
#         )

#     def forward_pass(
#         self,
#         q_params: QuantumParams,
#         x: jax.Array,
#         return_probs: Optional[bool] = False
#     ) -> jax.Array:
#         """
#         Performs a forward pass through the quantum model.

#         Parameters
#         ----------
#         q_params : QuantumParams
#             Parameters for the quantum circuit.
#         x : jax.Array
#             Input data to the quantum model.
#         return_probs : Optional[bool], by default False
#             Whether to return probabilities instead of expectation values.

#         Returns
#         -------
#         jax.Array
#             Output of the quantum model.
#         """
#         dev = qml.device(
#             name="default.qubit", wires=self._num_qubits)

#         @qml.qnode(device=dev, interface="jax")
#         def _q_node():
#             self.quantum_circuit(
#                 q_params=q_params, x_data=x)

#             if not return_probs:
#                 return [
#                     qml.expval(self._measurement_op(i))
#                     for i in range(self.num_measurements)
#                 ]
#             else:
#                 return qml.probs(wires=range(self._num_qubits))

#         return jnp.array(_q_node()).T

#     def __call__(
#         self,
#         q_params: QuantumParams,
#         x: jax.Array,
#         return_probs: Optional[bool] = False
#     ):
#         """
#         Execute a forward pass through the model.
#         """
#         return self.forward_pass(
#             q_params=q_params,
#             x=x,
#             return_probs=return_probs
#         )


# class HybridModule:
#     """
#     Represents a hybrid model composed of both quantum and
#     classical components.

#     Attributes
#     ----------
#     components : ModuleComponents
#         List of components in the hybrid model, which can be
#         either quantum or classical models.
#     """
#     def __init__(
#         self,
#         components: list[Union[QuantumModule, ClassicalModule]]
#     ):
#         self.batch_norm = None
#         self.components = self._validate_components(
#             components=components)

#     @property
#     def name(self):
#         """Returns the name of the model class."""
#         return self.__class__.__name__

#     def _validate_components(
#         self,
#         components: list[Union[QuantumModule, ClassicalModule]]
#     ) -> ModuleComponents:
#         """
#         Validates the components of the hybrid model to ensure there
#         is at least one QuantumModule and one ClassicalModule.

#         Parameters
#         ----------
#         components : list[Union[QuantumModule, ClassicalModule]]
#             List of components in the hybrid model.

#         Returns
#         -------
#         ModuleComponents
#             The validated list of components.

#         Raises
#         ------
#         ValueError
#             If the components do not include at least one
#             QuantumModel and one ClassicalModule.
#         """
#         has_classical = False
#         has_quantum = False

#         for component in components:
#             if isinstance(component, QuantumModule):
#                 has_quantum = True
#             elif isinstance(component, ClassicalModule):
#                 has_classical = True
#                 self.batch_norm = component.batch_norm

#             if has_quantum and has_classical:
#                 break

#         if not has_quantum:
#             raise ValueError(
#                 "At least one QuantumModel component is neccessary.")

#         if not has_classical:
#             raise ValueError(
#                 "At least one ClassicalModule component is neccessary.")

#         return ModuleComponents(items=components)

#     def forward_pass(
#         self,
#         c_params: ClassicalParams,
#         q_params: QuantumParams,
#         batch_stats: BatchStats,
#         x: jax.Array,
#         c_training: bool = False,
#         q_return_probs: bool = False
#     ) -> Tuple[jax.Array, ClassicalUpdates]:
#         """
#         Performs a forward pass through the hybrid model.

#         Parameters
#         ----------
#         c_params : ClassicalParams
#             Parameters for the classical components in the hybrid model.
#         q_params : QuantumParams
#             Parameters for the quantum components in the hybrid model.
#         batch_stats : BatchStats
#             Batch normalization statistics for the classical component.
#         x : jax.Array
#             Input data to the hybrid model.
#         c_training : bool, optional
#             Whether the classical components are in training
#             mode, by default False.
#         q_return_probs : bool, optional
#             Whether the quantum components should return
#             probabilities, by default False.

#         Returns
#         -------
#         Tuple[jax.Array, ClassicalUpdates]
#             Output of the hybrid model and updates for the
#             classical components.
#         """
#         output = x
#         c_updates = {}

#         c_count, q_count = 0, 0
#         for idx, m in enumerate(self.components):
#             # Run the forward pass for the classical model
#             if m.module_type == ModuleType.CLASSICAL:
#                 # Run the forward pass
#                 output, updates = m(
#                     x=output,
#                     c_params=c_params[
#                         f"{ModuleType.CLASSICAL}_{c_count}"],
#                     batch_stats=batch_stats[
#                         f"{ModuleType.CLASSICAL}_{c_count}"],
#                     training=c_training)

#                 # Store the updates per each classical model
#                 if c_training:
#                     c_updates[
#                         f"{ModuleType.CLASSICAL}_{c_count}"
#                     ] = updates["batch_stats"]
#                 c_count += 1

#             # Run the forward pass for the quantum model
#             else:
#                 # Probabilities can only be returned in the last layer
#                 if idx + 1 < len(self.components):
#                     q_return_probs = False

#                 # Run the forward pass
#                 output = m(
#                     x=output,
#                     q_params=q_params[
#                         f"{ModuleType.QUANTUM}_{q_count}"],
#                     return_probs=q_return_probs
#                 )
#                 q_count += 1

#                 # Transpose output of the quantum model when
#                 # probabilities are returned
#                 if q_return_probs:
#                     output = jnp.transpose(output)

#         return output, ClassicalUpdates(params=c_updates)

#     def __call__(
#         self,
#         c_params: ClassicalParams,
#         q_params: QuantumParams,
#         batch_stats: BatchStats,
#         x: jax.Array,
#         c_training: bool = False,
#         q_return_probs: bool = False
#     ):
#         """
#         Execute a forward pass through the model.
#         """
#         return self.forward_pass(
#             c_params=c_params,
#             q_params=q_params,
#             batch_stats=batch_stats,
#             x=x,
#             c_training=c_training,
#             q_return_probs=q_return_probs
#         )


# Module = Union[ClassicalModule, QuantumModule, HybridModule]

Module = Union[ClassicalModule]
