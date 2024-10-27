"""
Module providing variational forms.
"""
from abc import abstractmethod

from typing import Tuple
from typing import Union
from typing import Callable
from typing import List
from typing import Optional

import jax
import jax.numpy as jnp
import pennylane as qml

from qjaxml.qcirc.entanglement import Entangler
from qjaxml.qcirc.utils import validate_function_args
from qjaxml.qcirc.utils import get_controlled_gate
from qjaxml.qcirc.utils import params_n_from_operators
from qjaxml.qcirc.utils import get_func_from_operators


class VariationalForm:
    """
    Abstract base class for quantum variational forms.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    controlled_gate : str
        Type of controlled gate to use.
    reps : Optional[int]
        Number of repetitions for the variational form, default is 1.

    Attributes
    ----------
    ROT_GATE_MAP : dict
        A mapping of rotation gate types to PennyLane operations.
    """

    ROT_GATE_MAP = {
        'RX': qml.RX, 'RY': qml.RY, 'RZ': qml.RZ
    }

    def __init__(
            self,
            n_qubits: int,
            controlled_gate: str,
            reps: Optional[int] = 1
    ):
        self._n_qubits = n_qubits
        self._controlled_gate = controlled_gate
        self._reps = reps

    def _get_rotation_gate(
            self,
            c_gate: str
    ) -> Callable:
        """
        Retrives the rotation gate operation.

        Parameters
        ----------
        c_gate : str
            The type of controlled gate to validate.

        Returns
        -------
        Callable
            Corresponding PennyLane operation if the gate type is valid.

        Raises
        ------
        ValueError
            If the provided gate type is not supported.
        """
        if c_gate not in self.ROT_GATE_MAP:
            raise ValueError(
                f"Invalid rotation gate type. "
                f"Supported types are {self.ROT_GATE_MAP.keys()}."
            )
        return self.ROT_GATE_MAP[c_gate]

    @property
    def num_params(self):
        """Returns the total number of variational form parameters."""
        return self._get_num_params()

    @abstractmethod
    def _get_num_params(self) -> int:
        """
        Abstract method for calculating the total number of parameters
        required for the ansatz.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def _variational_func(
            self,
            params: jax.Array
    ) -> None:
        """
        Abstract method for the variational form function.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def apply(
            self,
            params: jax.Array
    ) -> None:
        """
        Abstract method to apply the variational form to the quantum circuit.
        """
        raise NotImplementedError("Subclasses must implement this method.")


class Ansatz(VariationalForm):
    """
    Represents a quantum variational ansatz based on a user-defined variational
    function. Constructs a quantum circuit with a specified number of qubits,
    controlled gates, entanglement pattern, and repetitions. The variational
    function defines the rotation layers within the quantum circuit.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    variational_form : Union[Callable, Tuple[Tuple[str, Tuple[int]]]]
        User-defined variational form. It can be either a function that accept
        a single argument 'params', or a tuple of strings indicating the
        operator with wires to apply it to.
    num_params : Optional[int]
        Number of parameters required by the variational function.
    entanglement : Optional[Union[str, list[list[int]]]]
        Entanglement pattern to use. Can be a string (e.g., 'linear',
        'reverse_circular') or a list of lists of integers,
        default is 'linear'.
    controlled_gate : Optional[str] = 'CNOT'
        Type of controlled gate to use, default is 'CNOT'.
    skip_last_rotations : Optional[bool]
        If True, skips the rotation layer in the last repetition,
        default is False.

    Example
    -------
    >>> import numpy as np
    >>> from qiml.qml.circ.ansatz import Ansatz

    >>> def my_variational_function(params):
    ...     qml.RX(params[0], wires=[0])
    ...     qml.RY(params[1], wires=[1])
    ...     qml.RX(params[2], wires=[2])
    ...     qml.RY(params[3], wires=[3])
    ...     qml.RY(params[4], wires=[0])
    ...     qml.RX(params[5], wires=[2])

    >>> n_qubits = 4
    >>> num_params = 6
    >>> reps = 2

    >>> ansatz = Ansatz(
    ...     n_qubits=n_qubits,
    ...     num_params=num_params,
    ...     variational_form=my_variational_function,
    ...     entanglement='reverse_circular',
    ...     controlled_gate='CNOT',
    ...     skip_last_rotations=False,
    ...     reps=reps
    ... )

    >>> params = np.random.randn(ansatz.num_params)
    >>> print(qml.draw(ansatz.apply)(params))
    0: ──RX(-0.18)──RY(-0.95)───────╭X─╭●──||──RX(0.89)───RY(0.64)───────╭X─╭●──||──RX(-0.68)──RY(-0.53)─┤
    1: ──RY(-0.79)───────────────╭X─╰●─│───||──RY(1.38)───────────────╭X─╰●─│───||──RY(0.40)─────────────┤
    2: ──RX(0.31)───RX(0.19)──╭X─╰●────│───||──RX(-0.11)──RX(0.47)─╭X─╰●────│───||──RX(0.02)───RX(0.37)──┤
    3: ──RY(-0.28)────────────╰●───────╰X──||──RY(-1.47)───────────╰●───────╰X──||──RY(0.12)─────────────┤
    """
    def __init__(
            self,
            n_qubits: int,
            variational_form: Union[Callable, Tuple[Tuple[str, Tuple[int]]]],
            num_params: Optional[int] = 0,
            entanglement: Optional[Union[str, list[list[int]]]] = 'linear',
            controlled_gate: Optional[str] = 'CNOT',
            skip_last_rotations: Optional[bool] = False,
            reps: Optional[int] = 1
    ):
        super().__init__(
            n_qubits=n_qubits,
            controlled_gate='CNOT',
            reps=reps
        )

        if callable(variational_form):
            if not validate_function_args(variational_form, ['params']):
                raise ValueError(
                    "The variational_func must accept 'params' as an argument."
                )

            if num_params == 0:
                raise ValueError(
                    "The number of Ansatz parameters needs to be provided."
                )

            variational_func = variational_form
            self._num_params = num_params
            self._entanglement = Entangler(
                n_qubits=n_qubits,
                c_gate=controlled_gate,
                entanglement=entanglement
            )

        else:
            variational_func = get_func_from_operators(
                op_tuple=variational_form)
            self._num_params = params_n_from_operators(
                op_tuple=variational_form)
            self._entanglement = None
            skip_last_rotations = True

        self._variational_function = variational_func
        self._skip_last_rotations = skip_last_rotations

    def _get_num_params(self) -> int:
        """
        Calculate the total number of parameters required for the ansatz.

        Returns
        -------
        int
            The total number of parameters.
        """
        add_rep = 0 if self._skip_last_rotations else 1
        return (self._reps + add_rep) * self._num_params

    def _apply_rotation_layer(
            self, params: jax.Array
    ) -> None:
        """
        Apply the user-defined rotation layer to the quantum circuit.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the rotation layer.
        """
        self._variational_function(params)

    def _variational_func(
            self,
            params: jax.Array
    ) -> None:
        """
        Define and apply the variational form of the quantum circuit.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the variational function.
        """
        self._apply_rotation_layer(params=params)
        if self._entanglement:
            self._entanglement.apply()
        qml.Barrier()

    def apply(
            self,
            params: Optional[jax.Array] = None
    ) -> None:
        """
        Apply the variational ansatz to the quantum circuit.

        Parameters
        ----------
        params : Optional[jax.Array]
            Array of parameters for the entire variational form.
            If None, defaults to an array of zeros.

        Raises
        ------
        ValueError
            If the shape of the parameters array does not match the
            expected number of parameters.
        """
        if params is None:
            params = jnp.zeros(self._get_num_params())

        if len(params) != self.num_params:
            raise ValueError(
                f"Invalid parameters shape. "
                f"Expected {self.num_params}, got {len(params)}."
            )

        if self._skip_last_rotations:
            block_params_n = self._get_num_params() // self._reps
        else:
            block_params_n = self._get_num_params() // (self._reps + 1)

        for r in range(self._reps):
            params_subset = params[
                r * block_params_n: (r + 1) * block_params_n]
            self._variational_func(params=params_subset)

        if not self._skip_last_rotations:
            last_params_subset = params[
                self._reps * block_params_n:
                (self._reps + 1) * block_params_n
            ]
            self._apply_rotation_layer(params=last_params_subset)


class TwoLocal(VariationalForm):
    """
    The two-local circuit is a parameterized circuit consisting of alternating
    rotation layers and entanglement layers. The rotation layers apply
    single-qubit gates on all qubits, while the entanglement layers use
    two-qubit gates to entangle the qubits.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    rotation_blocks : Optional[Union[str, List[str]]]
        List of rotation gate types, defaults to 'RY'.
    controlled_gate : Optional[str]
        Type of controlled gate to use, defaults to 'CNOT'.
    entanglement : Optional[Union[str, List[List[int]]]]
        Entanglement pattern. Can be a string (e.g., 'linear', 'circular')
        or a list of lists of integers, defaults to 'linear'.
    skip_last_rotations : Optional[bool]
        Whether to skip rotations in the last repetition, defaults to False.
    reps : Optional[int]
        Number of repetitions of the rotation and entanglement layers,
        defaults to 1.

    Example
    -------
    >>> import numpy as np
    >>> from qiml.qml.circ.ansatz import TwoLocal

    >>> two_local = TwoLocal(
    ...     n_qubits=4,
    ...     rotation_blocks=['RY', 'RX'],
    ...     controlled_gate='CZ',
    ...     entanglement='circular',
    ...     skip_last_rotations=False,
    ...     reps=1
    ... )

    >>> params = np.random.randn(two_local.num_params)
    >>> print(qml.draw(two_local.apply)(params))
    0: ──RY(-0.09)──RX(1.03)──╭●───────╭Z──||──RY(0.43)───RX(0.86)──┤
    1: ──RY(-2.57)──RX(0.32)──╰Z─╭●────│───||──RY(-0.88)──RX(1.22)──┤
    2: ──RY(-0.46)──RX(0.68)─────╰Z─╭●─│───||──RY(-1.95)──RX(-0.50)─┤
    3: ──RY(-0.13)──RX(-0.12)───────╰Z─╰●──||──RY(-0.88)──RX(-1.12)─┤
    """
    def __init__(
            self,
            n_qubits: int,
            rotation_blocks: Optional[Union[str, List[str]]] = 'RY',
            entanglement: Optional[Union[str, List[List[int]]]] = 'linear',
            controlled_gate: Optional[str] = 'CNOT',
            skip_last_rotations: Optional[bool] = False,
            reps: Optional[int] = 1
    ):
        super().__init__(
            n_qubits=n_qubits,
            controlled_gate=controlled_gate,
            reps=reps
        )

        self._entanglement = Entangler(
            n_qubits=n_qubits,
            c_gate=controlled_gate,
            entanglement=entanglement
        )

        if not isinstance(rotation_blocks, list):
            rotation_blocks = [rotation_blocks]

        self._rotation_blocks = [
            self._get_rotation_gate(block_gate)
            for block_gate in rotation_blocks or ['RY']
        ]

        self._skip_last_rotations = skip_last_rotations

    def _get_num_params(self) -> int:
        """
        Calculates the total number of parameters required for the ansatz.
        """
        add_rep = 0 if self._skip_last_rotations else 1
        rot_block_n = len(self._rotation_blocks)
        return (self._reps + add_rep) * self._n_qubits * rot_block_n

    def _apply_rotation_layer(
            self, params: jax.Array
    ) -> None:
        """
        Apply the rotation layer to the quantum circuit.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the rotation layer, with shape
            corresponding to the rotation blocks and qubits.
        """
        for j, rot_ in enumerate(self._rotation_blocks):
            for q in range(self._n_qubits):
                rot_(params[j * self._n_qubits + q], wires=[q])

    def _variational_func(
            self,
            params: jax.Array
    ) -> None:
        """
        Define and apply the variational form of the quantum circuit.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the variational function.
        """
        self._apply_rotation_layer(params=params)
        self._entanglement.apply()
        qml.Barrier()

    def apply(
            self,
            params: Optional[jax.Array] = None
    ) -> None:
        """
        Apply the variational ansatz to the quantum circuit.

        Parameters
        ----------
        params : Optional[jax.Array]
            Array of parameters for the entire variational form.
            If None, defaults to an array of zeros.

        Raises
        ------
        ValueError
            If the shape of the parameters array does not match
            the expected number of parameters.
        """
        if params is None:
            params = jnp.zeros(self._get_num_params())

        if len(params) != self.num_params:
            raise ValueError(
                f"Invalid parameters shape. "
                f"Expected {self.num_params}, got {len(params)}."
            )

        if self._skip_last_rotations:
            block_params_n = self._get_num_params() // self._reps
        else:
            block_params_n = self._get_num_params() // (self._reps + 1)

        for r in range(self._reps):
            params_subset = params[
                r * block_params_n: (r + 1) * block_params_n
            ]
            self._variational_func(params=params_subset)

        if not self._skip_last_rotations:
            last_params_subset = params[
                self._reps * block_params_n:
                (self._reps + 1) * block_params_n
            ]
            self._apply_rotation_layer(params=last_params_subset)


class EfficientSU2(TwoLocal):
    """
    EfficientSU2 is a specialized two-local circuit that alternates between
    rotation and entanglement layers. It is designed to use exactly two
    rotation blocks: 'RY' and 'RX'. The rotation layers apply single-qubit
    gates on all qubits, while the entanglement layers use two-qubit gates
    to entangle the qubits.

    This class extends the TwoLocal ansatz by fixing the rotation blocks to
    'RY' and 'RX', and thus does not accept arbitrary rotation types.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    entanglement : Optional[Union[str, list[list[int]]]]
        Entanglement pattern. Can be a string (e.g., 'linear', 'circular')
        or a list of lists of integers, defult is 'linear'.
    skip_last_rotations : Optional[bool]
        Whether to skip rotations in the last repetition, default is False.
    reps : Optional[int]
        Number of repetitions of the rotation and entanglement layers,
        default is 1.

    Raises
    ------
    ValueError
        If `rotation_blocks` is not exactly ['RY', 'RX'].

    Example
    -------
    >>> import numpy as np
    >>> from qiml.qml.circ.ansatz import EfficientSU2

    >>> efficient_su2 = EfficientSU2(
    ...     n_qubits=4,
    ...     entanglement='circular',
    ...     skip_last_rotations=False,
    ...     reps=1
    ... )

    >>> params = np.random.randn(efficient_su2.num_params)
    >>> print(qml.draw(efficient_su2.apply)(params))
    0: ──RY(-1.39)─╭●───────╭X──||──RY(-0.78)─┤
    1: ──RY(-0.43)─╰X─╭●────│───||──RY(0.70)──┤
    2: ──RY(-1.07)────╰X─╭●─│───||──RY(0.25)──┤
    3: ──RY(1.27)────────╰X─╰●──||──RY(-0.70)─┤
    """
    def __init__(
            self,
            n_qubits: int,
            rotation_blocks: Optional[list[str]] = None,
            entanglement: Optional[Union[str, list[list[int]]]] = 'linear',
            skip_last_rotations: Optional[bool] = False,
            reps: Optional[int] = 1
    ):
        if rotation_blocks is None:
            rotation_blocks = ['RY', 'RX']
        elif len(rotation_blocks) != 2:
            raise ValueError(
                "EfficientSU2 requires exactly 2 rotation blocks."
            )

        super().__init__(
            n_qubits=n_qubits,
            rotation_blocks=rotation_blocks,
            controlled_gate='CNOT',
            entanglement=entanglement,
            skip_last_rotations=skip_last_rotations,
            reps=reps
        )


class TreeTensor(VariationalForm):
    """
    A quantum variational form using the TreeTensor ansatz, designed for
    binary classification models. This ansatz constructs a quantum circuit
    with a binary tree structure, where rotation layers and controlled gates
    are applied based on the tree structure.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit. Must be a power of two.
    controlled_gate : Optional[str]
        Type of controlled gate to use, default is 'CNOT'.
    reps : Optional[int]
        Number of repetitions of the variational form, default is 1.

    Raises
    ------
    ValueError
        If the number of qubits is not a power of two.

    Example
    -------
    >>> import numpy as np
    >>> from qiml.qml.circ.ansatz import TreeTensor

    >>> tree_tensor = TreeTensor(
    ...     n_qubits=4,
    ...     controlled_gate='CNOT',
    ...     reps=2
    ... )

    >>> params = np.random.randn(tree_tensor.num_params)
    >>> print(qml.draw(tree_tensor.apply)(params))
    0: ──RY(-0.11)─╭●──RY(0.77)──╭●──RY(-1.06)──||──RY(0.77)──╭●──RY(-0.29)─╭●──RY(0.10)──||─┤
    1: ──RY(0.38)──╰X────────────│──────────────||──RY(-2.16)─╰X────────────│─────────────||─┤
    2: ──RY(-0.17)─╭●──RY(-0.66)─╰X─────────────||──RY(-0.24)─╭●──RY(1.02)──╰X────────────||─┤
    3: ──RY(0.80)──╰X───────────────────────────||──RY(-1.17)─╰X──────────────────────────||─┤
    """
    def __init__(
            self,
            n_qubits: int,
            controlled_gate: Optional[str] = 'CNOT',
            reps: Optional[int] = 1
    ):
        # Check if n_qubits is a power of two
        if not (n_qubits & (n_qubits - 1)) == 0:
            raise ValueError(
                "TreeTensor ansatz requires the number of qubits "
                "to be a power of two."
            )

        self._layers = int(jnp.log2(n_qubits))

        super().__init__(
            n_qubits=n_qubits,
            controlled_gate=controlled_gate,
            reps=reps
        )

    def _get_num_params(self) -> int:
        """
        Calculate the total number of parameters required for
        the TreeTensor ansatz.
        """
        return (2 * self._n_qubits - 1) * self._reps

    def _variational_func(
            self,
            params: jax.Array
    ) -> None:
        """
        Define and apply the variational form of the quantum circuit
        using the TreeTensor ansatz.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the variational function.
        """
        for i in range(self._n_qubits):
            qml.RY(params[i], wires=[i])

        n_qubits = self._n_qubits
        for r in range(1, self._layers + 1):
            for s in range(0, 2 ** (self._layers - r)):
                target_wire = (s * 2 ** r)  # pylint: disable=C0325
                control_wire = target_wire + (2 ** (r - 1))

                qml.CNOT(wires=[target_wire, control_wire])
                qml.RY(params[n_qubits + s], wires=[target_wire])

            n_qubits += 2 ** (self._layers - r)
        qml.Barrier()

    def apply(
            self,
            params: Optional[jax.Array] = None
    ) -> None:
        """
        Apply the TreeTensor variational ansatz to the quantum circuit.

        Parameters
        ----------
        params : Optional[jax.Array]
            Array of parameters for the entire variational form.
            If None, initializes with zeros.
        """
        if params is None:
            params = jnp.zeros(self._get_num_params())

        if len(params) != self.num_params:
            raise ValueError(
                f"Invalid parameters shape. "
                f"Expected {self.num_params}, got {len(params)}."
            )

        block_params_n = int(self._get_num_params() / self._reps)
        for r in range(self._reps):
            params_subset = params[
                r * block_params_n: (r + 1) * block_params_n]
            self._variational_func(params=params_subset)


class StronglyEntanglingLayers(VariationalForm):
    """
    A quantum variational form using the Strongly Entangling Layers ansatz.
    This ansatz consists of a series of single-qubit rotations followed by
    entangling layers, inspired by he circuit-centric classifier design.

    Reference:
        https://docs.pennylane.ai/en/stable/code/api/pennylane.StronglyEntanglingLayers.html

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    controlled_gate : Optional[str]
        Type of controlled gate to use, default is 'CNOT'.
    n_layers : Optional[int]
        Number of strongly entangling layers, default is 1.
    ranges : Optional[List[int]]
        Sequence determining the range hyperparameter for each subsequent
        layer. The length of this list should match `n_layers`,
        default is None.

    Example
    -------
    >>> import numpy as np
    >>> from qiml.qml.circ.ansatz import StronglyEntanglingLayers

    >>> strong_ent = StronglyEntanglingLayers(
    ...     n_qubits=4,
    ...     controlled_gate='CNOT',
    ...     n_layers=2,
    ...     ranges=[1, 2]
    ... )

    >>> @qml.qnode(qml.device("default.qubit", wires=4))
    >>> def circ(params):
    ...     strong_ent.apply(params)
    ...     return qml.expval(qml.PauliZ(0))

    >>> params = np.random.randn(strong_ent.num_params)
    >>> print(qml.draw(circ, expansion_strategy='device')(params))
    0: ──Rot(-0.39,0.60,-0.15)─╭●───────╭X──Rot(-1.19,-1.06,-0.35)─╭●────╭X────┤  <Z>
    1: ──Rot(0.95,0.58,-1.11)──╰X─╭●────│───Rot(0.87,-0.78,-0.92)──│──╭●─│──╭X─┤
    2: ──Rot(0.58,-0.70,1.75)─────╰X─╭●─│───Rot(0.72,-0.37,-0.46)──╰X─│──╰●─│──┤
    3: ──Rot(-1.36,-1.99,0.76)───────╰X─╰●──Rot(0.15,0.75,-0.12)──────╰X────╰●─┤
    """
    def __init__(
            self,
            n_qubits: int,
            controlled_gate: Optional[str] = 'CNOT',
            n_layers: Optional[int] = 1,
            ranges: Optional[List[int]] = None
    ):
        super().__init__(
            n_qubits=n_qubits,
            controlled_gate=controlled_gate,
            reps=1
        )

        self._n_layers = n_layers
        self._ranges = ranges
        self._controlled_gate = get_controlled_gate(
            c_gate=controlled_gate
        )

    def _get_num_params(self) -> Tuple[int]:
        """
        Calculates the total number of parameters required for the ansatz.
        """
        return qml.StronglyEntanglingLayers.shape(
            n_layers=self._n_layers, n_wires=self._n_qubits
        )

    def _variational_func(
            self,
            params: jax.Array
    ) -> None:
        """
        Define and apply the variational form of the quantum circuit using
        the StronglyEntanglingLayers ansatz.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the variational function.
        """
        qml.StronglyEntanglingLayers(
            weights=params,
            wires=range(self._n_qubits),
            ranges=self._ranges,
            imprimitive=self._controlled_gate
        )

    def apply(
            self,
            params: Optional[jax.Array] = None
    ) -> None:
        """
        Apply the StronglyEntanglingLayers variational ansatz to the
        quantum circuit.

        Parameters
        ----------
        params : Optional[jax.Array]
            Array of parameters for the entire variational form.
            If None, initializes with zeros.
        """
        if params is None:
            params = jnp.zeros(self._get_num_params())

        self._variational_func(params=params)


class RandomLayers(VariationalForm):
    """
    A quantum variational form using the Random Layers ansatz. Layers are
    randomly chosen from single qubit rotations and 2-qubit entangling
    gates, acting on randomly chosen qubits.

    Reference:
        https://docs.pennylane.ai/en/stable/code/api/pennylane.RandomLayers.html

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    controlled_gate : Optional[str]
        Type of controlled gate to use, default is 'CNOT'.
    n_layers : Optional[int]
        Number of random layers, default is 1.
    ratio_imprim : Optional[float]
        Value between 0 and 1 that determines the ratio of
        imprimitive to rotation gates, default is 0.3.
    random_seed : Optional[int]
        Seed to generate random architecture, default is 42.

    Example
    -------
    >>> import numpy as np
    >>> from qiml.qml.circ.ansatz import RandomLayers

    >>> random_layer = RandomLayers(
    ...     n_qubits=4,
    ...     n_layers=2,
    ...     random_seed=18
    ... )

    >>> @qml.qnode(qml.device("default.qubit", wires=4))
    >>> def circ(params):
    ...     random_layer.apply(params)
    ...     return qml.expval(qml.PauliZ(0))

    >>> params = np.random.randn(random_layer.num_params)
    >>> print(qml.draw(circ, expansion_strategy='device')(params))
    0: ─╭X─╭●─────────────────────────────────╭●──RX(-0.09)─┤  <Z>
    1: ─│──╰X──────────RZ(0.11)──RY(-0.09)─╭X─╰X────────────┤
    2: ─│───RY(0.06)───────────────────────│────────────────┤
    3: ─╰●──RX(-0.08)──────────────────────╰●───────────────┤
    """
    def __init__(
            self,
            n_qubits: int,
            controlled_gate: Optional[str] = 'CNOT',
            n_layers: Optional[int] = 1,
            ratio_imprim: Optional[float] = 0.3,
            random_seed: Optional[int] = 42
    ):
        super().__init__(
            n_qubits=n_qubits,
            controlled_gate=controlled_gate,
            reps=1
        )

        self._n_layers = n_layers
        self._ratio_imprim = ratio_imprim
        self._random_seed = random_seed
        self._controlled_gate = get_controlled_gate(
            c_gate=controlled_gate
        )

    def _get_num_params(self) -> Tuple[int]:
        """
        Calculates the total number of parameters required for the ansatz.
        """
        return (self._n_layers, self._n_qubits + 1)

    def _variational_func(
            self,
            params: jax.Array
    ) -> None:
        """
        Define and apply the variational form of the quantum circuit using
        the RandomLayers ansatz.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the variational function.
        """
        qml.RandomLayers(
            weights=params,
            wires=range(self._n_qubits),
            ratio_imprim=self._ratio_imprim,
            imprimitive=self._controlled_gate,
            seed=self._random_seed
        )

    def apply(
            self,
            params: Optional[jax.Array] = None
    ) -> None:
        """
        Apply the RandomLayers variational ansatz to the quantum circuit.

        Parameters
        ----------
        params : Optional[jax.Array]
            Array of parameters for the entire variational form.
            If None, initializes with zeros.
        """
        if params is None:
            params = jnp.zeros(self.num_params)

        self._variational_func(params=params)


class SimplifiedTwoDesign(VariationalForm):
    """
    A quantum variational form using the SimplifiedTwoDesign ansatz.
    Layers consisting of a simplified 2-design architecture of Pauli-Y
    rotations and controlled-Z entanglers proposed in Cerezo et al. (2021).

    Reference:
        https://docs.pennylane.ai/en/stable/code/api/pennylane.SimplifiedTwoDesign.html

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    n_layers : Optional[int]
        Number of simplified two-design layers, default is 1.

    Example
    -------
    >>> import numpy as np
    >>> from qiml.qml.circ.ansatz import SimplifiedTwoDesign

    >>> two_design = SimplifiedTwoDesign(
    ...     n_qubits=4,
    ...     n_layers=2
    ... )

    >>> @qml.qnode(qml.device("default.qubit", wires=4))
    >>> def circ(params):
    ...     two_design.apply(params)
    ...     return qml.expval(qml.PauliZ(0))

    >>> params = [np.random.randn(*shape) for shape in two_design.num_params]
    >>> print(qml.draw(circ, expansion_strategy='device')(params))
    0: ──RY(0.19)──╭●──RY(0.37)────────────────╭●──RY(0.56)────────────────┤  <Z>
    1: ──RY(1.07)──╰Z──RY(-1.18)─╭●──RY(-1.30)─╰Z──RY(0.10)──╭●──RY(-0.55)─┤
    2: ──RY(-1.56)─╭●──RY(-0.51)─╰Z──RY(-0.61)─╭●──RY(-0.83)─╰Z──RY(-0.60)─┤
    3: ──RY(-1.54)─╰Z──RY(1.95)────────────────╰Z──RY(-0.37)───────────────┤
    """
    def __init__(
            self,
            n_qubits: int,
            n_layers: Optional[int] = 1
    ):
        super().__init__(
            n_qubits=n_qubits,
            controlled_gate='CNOT',
            reps=1
        )

        self._n_layers = n_layers

    def _get_num_params(self) -> Tuple[int]:
        """
        Calculates the total number of parameters required for the ansatz.
        """
        return qml.SimplifiedTwoDesign.shape(
            n_layers=self._n_layers, n_wires=self._n_qubits
        )

    def _variational_func(
            self,
            params: jax.Array
    ) -> None:
        """
        Define and apply the variational form of the quantum circuit using
        the SimplifiedTwoDesign ansatz.

        Parameters
        ----------
        params : jax.Array
            Array of parameters for the variational function.
        """
        qml.SimplifiedTwoDesign(
            initial_layer_weights=params[0],
            weights=params[1],
            wires=range(self._n_qubits)
        )

    def apply(
            self,
            params: Optional[jax.Array] = None
    ) -> None:
        """
        Apply the SimplifiedTwoDesign variational ansatz to the
        quantum circuit.

        Parameters
        ----------
        params : Optional[jax.Array]
            Array of parameters for the entire variational form.
            If None, initializes with zeros.
        """
        if params is None:
            params = [
                jnp.zeros(shape) for shape in self.num_params
            ]

        self._variational_func(params=params)
