"""
Module providing classes representing classical, quantum and
hybrid models.
"""
from collections.abc import Callable

from typing import Union
from typing import Any
from typing import Optional
from typing import Tuple

import jax
import flax
import jax.numpy as jnp
import pennylane as qml
from flax.core import FrozenDict
from jax.tree_util import register_pytree_node_class

from qiml.core.parameters import ClassicalParams
from qiml.core.parameters import BatchStats
from qiml.core.parameters import QuantumParams
from qiml.core.parameters import ClassicalUpdates

from qiml.qml.circ.ansatz import VariationalForm
from qiml.qml.circ.data_encoding import FeatureMap
from qiml.qml.circ.data_encoding import AmplitudeEmbedding
from qiml.qml.circ.ansatz import SimplifiedTwoDesign
from qiml.utils.logging import Logger

# pylint: disable=W0221

logger = Logger("model.py")


@register_pytree_node_class
class ModelType:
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


class ClassicalModel:
    """
    Represents a classical neural network model.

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
        c_params: FrozenDict[str, Any],
        batch_stats: FrozenDict[str, Any],
        x: jax.Array,
        training: bool
    ) -> Tuple[jax.Array, Union[dict[str, jax.Array], None]]:
        """
        Performs a forward pass through the model.

        Parameters
        ----------
        c_params : FrozenDict[str, Any]
            Parameters of the classical model.
        batch_stats : FrozenDict[str, Any]
            Batch normalization statistics.
        x : jax.Array
            Input array to the model.
        training : bool
            Indicates whether the model is in training mode.

        Returns
        -------
        Tuple[jax.Array, Union[dict[str, jax.Array], None]]
            The output of the model and optionally updated batch statistics.
        """
        updates = None

        if self.batch_norm:
            if training:
                c_out, updates = self.module.apply(
                    {'params': c_params, 'batch_stats': batch_stats},
                    x, train=training, mutable=['batch_stats'])
            else:
                c_out = self.module.apply(
                    {'params': c_params, 'batch_stats': batch_stats},
                    x, train=training, mutable=False)
        else:
            c_out = self.module.apply(
                {'params': c_params}, x, train=training)

        return jax.numpy.array(c_out), updates

    def __call__(
        self,
        c_params: FrozenDict[str, Any],
        batch_stats: FrozenDict[str, Any],
        x: jax.Array,
        training: bool
    ):
        """
        Execute a forward pass through the model.
        """
        return self.forward_pass(
            c_params=c_params,
            batch_stats=batch_stats,
            x=x,
            training=training
        )


class QuantumModel:
    """
    Represents a quantum model with configurable properties and methods for
    constructing and simulating quantum circuits.

    Attributes
    ----------
    num_qubits : int
        Number of qubits in the quantum circuit.
    ansatz : VariationalForm
        The variational form (ansatz) used in the quantum circuit.
    feature_map : Optional[FeatureMap]
        Feature map for encoding data into the quantum circuit.
    num_layers : int
        Number of layers in the quantum circuit.
    measurement_op : Callable
        Measurement operation used in the quantum circuit.
    num_measurements : int
        Number of measurements to perform.
    data_reuploading : bool
        Whether to use data reuploading in the quantum circuit.
    """
    def __init__(
        self,
        num_qubits: int,
        ansatz: VariationalForm,
        feature_map: Optional[FeatureMap] = None,
        num_layers: Optional[int] = 1,
        measurement_op: Optional[Callable] = qml.PauliZ,
        num_measurements: Optional[int] = 1,
        data_reuploading: Optional[bool] = False
    ):
        if not self._is_valid_measurement_op(measurement_op):
            raise ValueError(
                "Invalid measurement operation provided."
            )

        if data_reuploading and isinstance(feature_map, AmplitudeEmbedding):
            raise ValueError(
                "Data reuploading is not supported with AmplitudeEmbedding "
                "feature map."
            )

        if feature_map is None and data_reuploading:
            raise ValueError(
                "Data reuploading requires a feature map to be provided."
            )

        if isinstance(ansatz, SimplifiedTwoDesign) and num_layers != 1:
            logger.warning(
                "For SimplifiedTwoDesign the number of layers needs to "
                "be defined during the class instantiation. Setting the "
                "num_layers to 1."
            )
            num_layers = 1

        self._num_qubits = num_qubits
        self._ansatz = ansatz
        self._feature_map = feature_map
        self._num_layers = num_layers
        self._measurement_op = measurement_op
        self._data_reuploading = data_reuploading

        self.num_measurements = num_measurements
        self.params_shape = self._set_params_shape()

    @property
    def name(self):
        """Returns the name of the model class."""
        return self.__class__.__name__

    @staticmethod
    def _is_valid_measurement_op(
        measurement_op: Callable
    ) -> bool:
        """
        Checks if the given measurement operation is valid.

        Parameters
        ----------
        measurement_op : Callable
            The measurement operation to validate.

        Returns
        -------
        bool
            True if the measurement operation is valid, False otherwise.
        """
        return isinstance(measurement_op(0), qml.operation.Operation)

    def _set_params_shape(self) -> Tuple[int]:
        """
        Determines the shape of the model parameters.

        Returns
        -------
        Tuple[int]
            The shape of the model parameters.
        """
        if isinstance(self._ansatz, SimplifiedTwoDesign):
            return self._ansatz.num_params

        if isinstance(self._ansatz.num_params, int):
            if self._num_layers:
                return (self._num_layers, self._ansatz.num_params)
            return [self._ansatz.num_params]

        if self._num_layers:
            return (self._num_layers, *self._ansatz.num_params)
        return [*self._ansatz.num_params]

    def quantum_circuit(
        self,
        x_data: jax.Array,
        q_params: jax.Array
    ) -> None:
        """
        Constructs the quantum circuit for given data and parameters.

        Parameters
        ----------
        x_data : jax.Array
            Input data to the quantum circuit.
        q_params : jax.Array
            Parameters for the quantum circuit.
        """
        if not self._data_reuploading:
            if self._feature_map is not None:
                self._feature_map.apply(features=x_data)
            for i in range(self._num_layers):
                self._ansatz.apply(params=q_params[i])
                qml.Barrier(only_visual=True)
        else:
            for i in range(self._num_layers):
                self._feature_map.apply(features=x_data)
                self._ansatz.apply(params=q_params[i])
                qml.Barrier(only_visual=True)

    def draw_circuit(
        self,
        q_params: jax.Array,
        device_expansion: bool = False
    ) -> None:
        """
        Draws the quantum circuit.

        Parameters
        ----------
        q_params : jax.Array
            Parameters for the quantum circuit.
        device_expansion : bool, optional
            Whether to use device expansion strategy, by default False.
        """
        if isinstance(self._feature_map, AmplitudeEmbedding):
            aux_input = jnp.zeros(2 ** self._num_qubits)
        else:
            aux_input = jnp.zeros(self._num_qubits)

        @qml.qnode(device=qml.device("default.qubit", self._num_qubits))
        def draw_q_node(data, params):
            self.quantum_circuit(data, params)
            return [
                qml.expval(self._measurement_op(i))
                for i in range(self.num_measurements)
            ]

        # Print the circuit drawing
        strategy = 'device' if device_expansion else 'gradient'
        print(qml.draw(
            qnode=draw_q_node,
            expansion_strategy=strategy,
            show_matrices=False)(aux_input, q_params)
        )

    def forward_pass(
        self,
        q_params: jax.Array,
        x: jax.Array,
        return_probs: Optional[bool] = False
    ) -> jax.Array:
        """
        Performs a forward pass through the quantum model.

        Parameters
        ----------
        q_params : jax.Array
            Parameters for the quantum circuit.
        x : jax.Array
            Input data to the quantum model.
        return_probs : Optional[bool], by default False
            Whether to return probabilities instead of expectation values.

        Returns
        -------
        jax.Array
            Output of the quantum model.
        """
        dev = qml.device(
            name="default.qubit", wires=self._num_qubits)

        @qml.qnode(device=dev, interface="jax")
        def _q_node():
            self.quantum_circuit(
                x_data=x, q_params=q_params)

            if not return_probs:
                return [
                    qml.expval(self._measurement_op(i))
                    for i in range(self.num_measurements)
                ]
            else:
                return qml.probs(wires=range(self._num_qubits))

        return jnp.array(_q_node()).T

    def __call__(
        self,
        q_params: jax.Array,
        x: jax.Array,
        return_probs: Optional[bool] = False
    ):
        """
        Execute a forward pass through the model.
        """
        return self.forward_pass(
            q_params=q_params,
            x=x,
            return_probs=return_probs
        )


class HybridModel:
    """
    Represents a hybrid model composed of both quantum and
    classical components.

    Attributes
    ----------
    components : list[Union[QuantumModel, ClassicalModel]]
        List of components in the hybrid model, which can be
        either quantum or classical models.
    """
    def __init__(
        self,
        components: list[Union[QuantumModel, ClassicalModel]]
    ):
        self.batch_norm = None
        self.components = self._validate_components(
            components=components)
        
    @property
    def name(self):
        """Returns the name of the model class."""
        return self.__class__.__name__

    def _validate_components(
        self,
        components: list[Union[QuantumModel, ClassicalModel]]
    ) -> list[Union[QuantumModel, ClassicalModel]]:
        """
        Validates the components of the hybrid model to ensure there
        is at least one QuantumModel and one ClassicalModel.

        Parameters
        ----------
        components : list[Union[QuantumModel, ClassicalModel]]
            List of components in the hybrid model.

        Returns
        -------
        list[Union[QuantumModel, ClassicalModel]]
            The validated list of components.

        Raises
        ------
        ValueError
            If the components do not include at least one
            QuantumModel and one ClassicalModel.
        """
        has_classical = False
        has_quantum = False

        for component in components:
            if isinstance(component, QuantumModel):
                has_quantum = True
            elif isinstance(component, ClassicalModel):
                has_classical = True
                self.batch_norm = component.batch_norm

            if has_quantum and has_classical:
                break

        if not has_quantum:
            raise ValueError(
                "At least one QuantumModel component is neccessary.")

        if not has_classical:
            raise ValueError(
                "At least one ClassicalModel component is neccessary.")

        return components

    def forward_pass(
        self,
        c_params: ClassicalParams,
        q_params: QuantumParams,
        batch_stats: BatchStats,
        x: jax.Array,
        c_training: bool = False,
        q_return_probs: bool = False
    ) -> Tuple[jax.Array, ClassicalUpdates]:
        """
        Performs a forward pass through the hybrid model.

        Parameters
        ----------
        c_params : OrderedDict
            Parameters for the classical components in the hybrid model.
        q_params : OrderedDict
            Parameters for the quantum components in the hybrid model.
        batch_stats : OrderedDict
            Batch normalization statistics for the classical component.
        x : jax.Array
            Input data to the hybrid model.
        c_training : bool, optional
            Whether the classical components are in training
            mode, by default False.
        q_return_probs : bool, optional
            Whether the quantum components should return
            probabilities, by default False.

        Returns
        -------
        Tuple[jax.Array, OrderedDict]
            Output of the hybrid model and updates for the
            classical components.
        """
        output = x
        c_updates = ClassicalUpdates()

        c_count, q_count = 0, 0
        for idx, m in enumerate(self.components):
            # Run the forward pass for the classical model
            if isinstance(m, ClassicalModel):
                # Unpack the classical parameters
                params = c_params[
                    f"{ModelType.CLASSICAL}_{c_count}"]
                stats = batch_stats[
                    f"{ModelType.CLASSICAL}_{c_count}"]

                # Run the forward pass
                output, updates = m.forward_pass(
                    x=output,
                    c_params=params,
                    batch_stats=stats,
                    training=c_training)

                # Store the updates per each classical model
                if c_training:
                    stats_updates = updates["batch_stats"]
                    c_updates[
                        f"{ModelType.CLASSICAL}_{c_count}"] = stats_updates
                c_count += 1

            # Run the forward pass for the quantum model
            else:
                # Unpack the quantum parameters
                params = q_params[
                    f"{ModelType.QUANTUM}_{q_count}"]

                # Probabilities can only be returned in the last layer
                if idx + 1 < len(self.components):
                    q_return_probs = False

                # Run the forward pass
                output = m.forward_pass(
                    x=output, q_params=params, return_probs=q_return_probs)
                q_count += 1

                # Transpose output of the quantum model when
                # probabilities are returned
                if q_return_probs:
                    output = jnp.transpose(output)

        return output, c_updates

    def __call__(
        self,
        c_params: ClassicalParams,
        q_params: QuantumParams,
        batch_stats: BatchStats,
        x: jax.Array,
        c_training: bool = False,
        q_return_probs: bool = False
    ):
        """
        Execute a forward pass through the model.
        """
        return self.forward_pass(
            c_params=c_params,
            q_params=q_params,
            batch_stats=batch_stats,
            x=x,
            c_training=c_training,
            q_return_probs=q_return_probs
        )


Model = Union[ClassicalModel, QuantumModel, HybridModel]
