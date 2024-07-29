"""
Module providing functionalities for generating quantum circuit
entanglement patterns.
"""
from typing import Any
from typing import List
from typing import Union

from qiml.qml.circ.utils import get_controlled_gate


def _apply_linear(
        n_qubits: int,
        controlled_gate: Any,
        reverse: bool = False
) -> None:
    """
    Applies a linear entanglement pattern to the quantum circuit.

    Parameters
    ----------
    n_qubits : int
        The number of qubits in the circuit.
    controlled_gate : Any
        The controlled gate function to apply.
    reverse : bool, optional
        If True, applies the entanglement in reverse order,
        default is False.
    """
    if reverse:
        qubit_range = range(n_qubits - 1, 0, -1)
    else:
        qubit_range = range(n_qubits - 1)

    for i in qubit_range:
        target_qubit = i + 1 if not reverse else i - 1
        controlled_gate(wires=[i, target_qubit])


def _apply_circular(
        n_qubits: int,
        controlled_gate: Any,
        reverse: bool = False
) -> None:
    """
    Applies a circular entanglement pattern to the quantum circuit.

    Parameters
    ----------
    n_qubits : int
        The number of qubits in the circuit.
    controlled_gate : Any
        The controlled gate function to apply.
    reverse : bool, optional
        If True, applies the entanglement in reverse order,
        default is False.
    """
    _apply_linear(
        n_qubits=n_qubits,
        controlled_gate=controlled_gate,
        reverse=reverse
    )

    if reverse:
        controlled_gate(wires=[0, n_qubits - 1])
    else:
        controlled_gate(wires=[n_qubits - 1, 0])


def _apply_full(
        n_qubits: int,
        controlled_gate: Any
) -> None:
    """
    Applies a full entanglement pattern to the quantum circuit.

    Parameters
    ----------
    n_qubits : int
        The number of qubits in the circuit.
    controlled_gate : Any
        The controlled gate function to apply.
    """
    for i in range(n_qubits - 1):
        for j in range(i + 1, n_qubits):
            controlled_gate(wires=[i, j])


ENT2FN = {
    'linear': _apply_linear,
    'reverse_linear': lambda n, g: _apply_linear(n, g, reverse=True),
    'circular': _apply_circular,
    'reverse_circular': lambda n, g: _apply_circular(n, g, reverse=True),
    'full': _apply_full
}


class Entangler:
    """
    A class that creates entanglement patterns for quantum circuits using
    controlled gates. It supports predefined entanglement patterns such as
    linear, circular, full, and their reverse variants. Additionally,
    it allows for custom entanglement schemes.

    Parameters
    ----------
    n_qubits : int
        The number of qubits in the quantum circuit.
    c_gate : str, optional
        The type of controlled gate to use. Defaults to 'CNOT'.
    entanglement : Union[str, List[List[int]]], optional
        The entanglement pattern. Can be a string for predefined patterns
        or a list of qubit pairs for custom entanglement. Defaults to 'linear'.
    """
    def __init__(
            self,
            n_qubits: int,
            c_gate: str = 'CNOT',
            entanglement: Union[str, List[List[int]]] = 'linear'
    ):
        self._n_qubits = n_qubits
        self._c_gate = get_controlled_gate(c_gate)
        self._entanglement = entanglement

    def _apply_custom(
            self,
            entanglement_scheme: List[List[int]]
    ) -> None:
        """
        Applies a custom entanglement pattern to the quantum circuit.

        Parameters
        ----------
        entanglement_scheme : List[List[int]]
            A list of qubit pairs specifying the custom entanglement pattern.

        Raises
        ------
        ValueError
            If the entanglement scheme is invalid or contains qubit indices
            outside the range of available qubits.
        """
        for pair in entanglement_scheme:
            if len(pair) != 2 or not all(
                0 <= qubit < self._n_qubits for qubit in pair
            ):
                raise ValueError(
                    f"Custom entanglement scheme must be a list of valid "
                    f"qubit pairs with qubit indices in the range "
                    f" 0 to {self._n_qubits - 1}."
                )
            self._c_gate(wires=pair)

    def apply(self) -> None:
        """
        Applies the specified entanglement pattern to the quantum circuit.

        Raises
        ------
        ValueError
            If the entanglement type is not recognized or supported.
        """
        if isinstance(self._entanglement, list):
            self._apply_custom(self._entanglement)
        else:
            entanglement_func = ENT2FN.get(
                self._entanglement)
            if not entanglement_func:
                raise ValueError(
                    f"Invalid entanglement type. Supported types are: "
                    f"{list(ENT2FN.keys())}."
                )
            entanglement_func(self._n_qubits, self._c_gate)
