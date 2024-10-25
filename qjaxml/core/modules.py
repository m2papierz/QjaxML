"""
Module providing classes representing classical, quantum and
hybrid models.
"""
from itertools import chain

from typing import Union
from typing import Any
from typing import Optional
from typing import Tuple
from typing import List
from typing import Callable

import jax
import jax.numpy as jnp

import flax
from flax import struct
import pennylane as qml

from qjaxml.core.parameters import ModuleParams
from qjaxml.core.parameters import BatchStats
from qjaxml.core.parameters import Updates

from qjaxml.qcirc.ansatz import VariationalForm
from qjaxml.qcirc.data_encoding import FeatureMap
from qjaxml.qcirc.data_encoding import AmplitudeEmbedding
from qjaxml.qcirc.ansatz import SimplifiedTwoDesign
from qjaxml.utils.logging import Logger

logger = Logger("modules.py")

# pylint: disable=W0221


@struct.dataclass
class IndexTracker:
    """Helper class for tracking HybridModule components indices."""
    c_idx: int = struct.field(default=0, pytree_node=False)
    bs_idx: int = struct.field(default=0, pytree_node=False)


@struct.dataclass
class ModuleType:
    """Module types map."""
    CLASSICAL: int = struct.field(default=0, pytree_node=False)
    QUANTUM: int = struct.field(default=1, pytree_node=False)
    HYBRID: int = struct.field(default=2, pytree_node=False)


class ClassicalModule:
    """
    Represents a classical model module.

    Attributes
    ----------
    module : flax.linen.Module
        The Flax module representing the neural network.
    params_shape : Tuple
        Shape of the model parameters.
    """
    def __init__(
        self,
        input_shape: Union[int, Tuple[int]],
        flax_module: flax.linen.Module
    ) -> None:
        self.module = flax_module
        self.params_shape = self._set_params_shape(
            input_shape=input_shape)

        if "batch_norm" not in flax_module.__dict__.keys():
            raise AttributeError(
                "Flax module needs to have batch_norm filed to be "
                "used in ClassicalModule."
            )
        self.batch_norm = flax_module.batch_norm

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

        if not input_shape[0] == 1:
            return (1, *input_shape)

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
        updates = {'batch_stats': None}

        if self.batch_norm:
            if training:
                c_out, updates = self.module.apply(
                    {
                        'params': params[0],
                        'batch_stats': batch_stats[0]
                    },
                    x, train=training, mutable=['batch_stats'])
            else:
                c_out = self.module.apply(
                    {
                        'params': params[0],
                        'batch_stats': batch_stats[0]
                    },
                    x, train=training, mutable=False)
        else:
            c_out = self.module.apply(
                {'params': params[0]}, x, train=training)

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


class QuantumModule:
    """
    Represents a quantum model with configurable properties and methods for
    constructing and simulating quantum circuits.

    Attributes
    ----------
    num_qubits : int
        Number of qubits in the quantum circuit.
    ansatz : Union[VariationalForm, List[VariationalForm]]
        The variational form or a list of variational forms to use
    feature_map : Optional[FeatureMap]
        The feature map to use for embedding classical data, by default None.
    num_layers : Optional[int]
        Number of layers in the quantum circuit, i.e. the number of the
        repetitions of the ansatz, by default 1.
    measurement_op : Optional[Callable]
        The measurement operation to apply on the quantum circuit,
        by default qml.PauliZ.
    num_measurements : Optional[int]
        The number of measurements to perform, by default 1.
    data_reuploading : Optional[bool]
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
                "be defined during the SimplifiedTwoDesign instantiation. "
                "Setting the num_layers to 1."
            )
            num_layers = 1

        if isinstance(ansatz, list):
            if num_layers != 1:
                logger.warning(
                    f"If the list of ansatz is provided, the number of "
                    f"layers is defined by the number of ansatz in the list. "
                    f"Setting num_layers parameter to: {len(ansatz)}."
                )

            if not all(isinstance(a, VariationalForm) for a in ansatz):
                raise TypeError(
                    "Ansatz must be an instance of class"
                    "qiml.qml.ansatz.VariationalForm."
                )

            num_layers = len(ansatz)

            if any(isinstance(a, SimplifiedTwoDesign) for a in ansatz):
                logger.warning(
                    "For SimplifiedTwoDesign the number of layers needs to "
                    "be defined during the SimplifiedTwoDesign instantiation, "
                    "hence one cannot provide the list of SimplifiedTwoDesign "
                    "ansatz. Setting ansatz to the first SimplifiedTwoDesign "
                    "instance in the list."
                )
                ansatz = ansatz[0]
                num_layers = 1
        else:
            if not isinstance(ansatz, VariationalForm):
                raise TypeError(
                    "Ansatz must be an instance of class"
                    "qiml.qml.ansatz.VariationalForm."
                )
            ansatz = [ansatz]

        self._num_qubits = num_qubits
        self._ansatz = ansatz
        self._feature_map = feature_map
        self._num_layers = num_layers
        self._measurement_op = measurement_op
        self._data_reuploading = data_reuploading

        self.num_measurements = num_measurements
        self.params_shape = self._set_params_shape(depth=1)

        self._qnode = qml.qnode(
            device=qml.device(
                name="default.qubit", wires=self._num_qubits),
            interface="jax"
        )(self._quantum_circuit_wrapper)

    @property
    def name(self):
        """Returns the name of the model class."""
        return self.__class__.__name__

    @property
    def module_type(self):
        """Returns the module type."""
        return ModuleType.QUANTUM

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

    def _set_params_shape(
        self,
        depth: int
    ) -> List[Tuple[int]]:
        """
        Determines the shape of the module parameters for all ansatz.

        Parameters
        ----------
        depth : int
            The depth of the quantum circuit, used to repeat the parameters.

        Returns
        -------
        List[Tuple[int]]
            The shape of the model parameters for all module ansatz.
        """
        if isinstance(self._ansatz[0], SimplifiedTwoDesign):
            return [self._ansatz[0].num_params]

        def _ansatz_params_shape(ansatz):
            """Return tuple shape of ansatz parameters"""
            if isinstance(ansatz.num_params, int):
                return (1, ansatz.num_params)
            return (1, *ansatz.num_params)

        params_shape = []
        if len(self._ansatz) > 1:
            # Define shape of parameters per each ansatz
            for ansatz in self._ansatz:
                params_shape.append(
                    _ansatz_params_shape(ansatz))
        else:
            # Define shape of parameters per ansatz for each layer
            for _ in range(self._num_layers):
                params_shape.append(
                    _ansatz_params_shape(self._ansatz[0]))
        return depth, params_shape

    def quantum_circuit(
        self,
        x_data: jax.Array,
        params: ModuleParams
    ) -> None:
        """
        Constructs the quantum circuit for given data and parameters.

        Parameters
        ----------
        x_data : jax.Array
            Input data to the quantum circuit.
        params : ModuleParams
            Parameters for the quantum circuit.
        """
        # Cache class attributes to local variables for faster access
        feature_map = self._feature_map
        ansatz = self._ansatz
        data_reuploading = self._data_reuploading
        _, shapes = self.params_shape

        num_layers = len(shapes)
        num_ansatz = len(ansatz)

        # Apply feature map once if data reuploading is disabled
        if not data_reuploading:
            feature_map.apply(features=x_data)

        if num_ansatz > 1:
            # Multiple ansatz layers
            for i in range(num_layers):
                if data_reuploading:
                    feature_map.apply(features=x_data)
                ansatz_layer = ansatz[i]
                ansatz_layer.apply(params=params[i])
        else:
            # Single ansatz layer reused across all layers
            single_ansatz = ansatz[0]
            for i in range(num_layers):
                if data_reuploading:
                    feature_map.apply(features=x_data)
                single_ansatz.apply(params=params[i])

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
        # Extract the depth of the quantum circuit
        depth, _ = self.params_shape

        # Initiate auxilary data
        if isinstance(self._feature_map, AmplitudeEmbedding):
            aux_input = jnp.zeros(depth * 2 ** self._num_qubits)
        else:
            aux_input = jnp.zeros(depth * self._num_qubits)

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
            level=strategy,
            show_matrices=False)(aux_input, params)
        )

    def _quantum_circuit_wrapper(
        self,
        params: ModuleParams,
        x: jax.Array,
        return_probs: Optional[bool] = False
    ) -> Union[List, jax.Array]:
        """
        Executes the quantum circuit with the given parameters and input data.

        This wrapper function is used as a QNode in PennyLane. It constructs
        the quantum circuit, applies the feature map and ansatz, and returns
        either expectation values or probability distributions based on the
        `return_probs` flag.

        Parameters
        ----------
        params : ModuleParams
            Parameters for the quantum circuit.
        x : jax.Array
            Input data to the quantum circuit.
        return_probs : bool
            If True, returns the probability distribution of measurement
            outcomes.

        Returns
        -------
        Union[List, jax.Array]
            - If `return_probs` is False, returns a list of expectation values.
            - If `return_probs` is True, returns a JAX array of probability
              distributions.
        """
        # Apply the quantum circuit
        self.quantum_circuit(x_data=x, params=params)

        # Return either expectation values or probabilities
        if not return_probs:
            return [
                qml.expval(self._measurement_op(i))
                for i in range(self.num_measurements)
            ]
        return qml.probs(wires=range(self._num_qubits))

    def forward_pass(
        self,
        params: ModuleParams,
        x: jax.Array,
        return_probs: Optional[bool] = False
    ) -> jax.Array:
        """
        Performs a forward pass through the quantum model.
        """
        return jnp.array(self._qnode(
            params=params,
            x=x,
            return_probs=return_probs
        )).T

    def __call__(
        self,
        params: ModuleParams,
        x: jax.Array,
        return_probs: Optional[bool] = False
    ) -> jax.Array:
        """
        Execute a forward pass through the model.
        """
        return self.forward_pass(
            params=params,
            x=x,
            return_probs=return_probs
        )


class HybridModule:
    """
    Represents a hybrid model composed of both quantum and classical
    components. The components can be organised and applied in either
    sequential or parallel manner based on the structure of the
    components list provided to the module.

    Attributes
    ----------
    components : List[Union[QuantumModule, ClassicalModule, List]]
        List of components in the hybrid model, which can be
        either quantum or classical models, organized as follows:
        - [c_m, q_m, c_m] -> sequential execution of modules
        - [[c_m, q_m]] -> parallel execution of modules
        - [[c_m1, q_m1], c_m2] -> parallel followed by sequential execution
        - [c_m1, [c_m2, q_m1]] -> sequential followed by parallel execution
    """
    def __init__(
        self,
        components: List[Union[QuantumModule, ClassicalModule, List]]
    ):
        self.components = components
        self.batch_norm = self._batch_norm()
        self.q_indices = self._q_indices()
        self.num_components = self._num_components()

        # Initiate forward pass boolean flags
        self._c_training = None
        self._q_return_probs = None

    @property
    def name(self):
        """Returns the name of the model class."""
        return self.__class__.__name__

    @property
    def module_type(self):
        """Returns the module type."""
        return ModuleType.HYBRID

    def _batch_norm(self) -> List[bool]:
        """Returns list of batch_norm bools from classical components."""
        return [
            getattr(_c, "batch_norm", False)
            for c in self.components
            for _c in (c if isinstance(c, list) else [c])
            if isinstance(_c, ClassicalModule)
        ]

    def _q_indices(self) -> List[int]:
        """Returns list of quantum component indices."""
        return [
            idx for idx, c in enumerate(
                list(chain.from_iterable(
                    c if isinstance(c, (list, tuple)) else [c]
                    for c in self.components
                ))
            ) if isinstance(c, QuantumModule)
        ]

    def _num_components(self) -> int:
        return len([
            idx for idx, c in enumerate(
                list(chain.from_iterable(
                    c if isinstance(c, (list, tuple)) else [c]
                    for c in self.components
                ))
            )
        ])

    def _forward_m(
        self,
        module: Union[ClassicalModule, QuantumModule],
        indices: IndexTracker,
        params: ModuleParams,
        batch_stats: BatchStats,
        x: jax.Array,
        c_updates: Updates
    ) -> Tuple[jax.Array, Updates, IndexTracker]:
        """
        Forward pass for a single module, either classical or quantum.

        Parameters
        ----------
        module : Union[ClassicalModule, QuantumModule]
            The module to perform the forward pass on.
        indices : IndexTracker
            Tracks the indices for parameters and batch statistics.
        params : ModuleParams
            Parameters for the module.
        batch_stats : BatchStats
            Batch statistics for the module.
        x : jax.Array
            Input data.
        c_updates : Updates
            Updates to batch statistics for classical modules.

        Returns
        -------
        Tuple[jax.Array, Updates, IndexTracker]
            Output of the module, updates for the classical
            components, and updated index tracker.
        """
        q_return_probs = self._q_return_probs

        # Handle classical module forward pass
        if module.module_type == ModuleType.CLASSICAL:
            # Run the forward pass
            output, updates = module(
                x=x,
                params=params[indices.c_idx],
                batch_stats=batch_stats[indices.bs_idx],
                training=self._c_training
            )

            # Store the updates per each classical model
            if self._c_training:
                c_updates.append(updates["batch_stats"])

            # Increment batch statistics index
            indices = indices.replace(bs_idx=indices.bs_idx + 1)

        # Handle quantum module forward pass
        if module.module_type == ModuleType.QUANTUM:
            # Probabilities can only be returned in the last layer
            if not indices.c_idx + 1 == self.num_components:
                q_return_probs = False

            # Run the forward pass
            output = module(
                x=x,
                params=params[indices.c_idx],
                return_probs=q_return_probs
            )

            # Transpose probabilities
            if q_return_probs:
                output = jnp.transpose(output)

        # Increment component index
        indices = indices.replace(c_idx=indices.c_idx + 1)

        return output, c_updates, indices

    def _forward_c(
        self,
        component: Union[ClassicalModule, QuantumModule, List],
        indices: IndexTracker,
        params: ModuleParams,
        batch_stats: BatchStats,
        x: jax.Array,
        c_updates: Updates
    ) -> Tuple[jax.Array, Updates, IndexTracker]:
        """
        Forward pass for a single component composed of either single
        module or a list of modules.

        Parameters
        ----------
        component : Union[ClassicalModule, QuantumModule, List]
            The component to perform the forward pass on.
        indices : IndexTracker
            Tracks the indices for parameters and batch statistics.
        params : ModuleParams
            Parameters for the components.
        batch_stats : BatchStats
            Batch statistics for the components.
        x : jax.Array
            Input data.
        c_updates : Updates
            Updates to batch statistics for classical modules.

        Returns
        -------
        Tuple[jax.Array, Updates, IndexTracker]
            Output of the component, updates for the classical
            components, and updated index tracker.
        """
        # Handle parallel modules recursively
        if isinstance(component, list):
            parallel_outputs = []

            # Run each parallel component
            for parallel_c in component:
                output, c_updates, indices = self._forward_c(
                    component=parallel_c,
                    indices=indices,
                    params=params,
                    batch_stats=batch_stats,
                    c_updates=c_updates,
                    x=x
                )
                parallel_outputs.append(output)

            # Linear combination of parallel outputs
            combined_output = jnp.sum(
                jnp.array(parallel_outputs), axis=0)

            return combined_output, c_updates, indices

        # Handle single module forward pass
        return self._forward_m(
            module=component,
            indices=indices,
            params=params,
            batch_stats=batch_stats,
            c_updates=c_updates,
            x=x
        )

    def forward_pass(
        self,
        params: ModuleParams,
        batch_stats: BatchStats,
        x: jax.Array
    ) -> Tuple[jax.Array, Updates]:
        """
        Performs a forward pass through the hybrid model.

        Parameters
        ----------
        params : ModuleParams
            Parameters for the module components.
        batch_stats : BatchStats
            Batch normalization statistics for the classical component.
        x : jax.Array
            Input data to the hybrid model.

        Returns
        -------
        Tuple[jax.Array, Updates]
            Output of the hybrid model and updates for the
            classical components.
        """
        output = x
        c_updates = []
        indices = IndexTracker()

        # Run forward pass through all module components
        for component in self.components:
            output, c_updates, indices = self._forward_c(
                component=component,
                indices=indices,
                params=params,
                batch_stats=batch_stats,
                c_updates=c_updates,
                x=output
            )

        return output, Updates(params=c_updates)

    def __call__(
        self,
        params: ModuleParams,
        batch_stats: BatchStats,
        x: jax.Array,
        c_training: Optional[bool] = False,
        q_return_probs: Optional[bool] = False
    ):
        """
        Execute a forward pass through the module.

        Parameters
        ----------
        params : ModuleParams
            Parameters for the module components.
        batch_stats : BatchStats
            Batch normalization statistics for the classical component.
        x : jax.Array
            Input data to the hybrid model.
        c_training : Optional[bool]
            Whether the classical components are in training
            mode, by default False.
        q_return_probs : Optional[bool]
            Whether the quantum components should return
            probabilities, by default False.

        Returns
        -------
        Tuple[jax.Array, Updates]
            Output of the hybrid model and updates for the
            classical components.
        """
        self._c_training = c_training
        self._q_return_probs = q_return_probs

        return self.forward_pass(
            params=params,
            batch_stats=batch_stats,
            x=x
        )


Module = Union[ClassicalModule, QuantumModule, HybridModule]
