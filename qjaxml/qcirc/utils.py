"""
Module providing utilities for quantum circuit functionalities.
"""
import inspect
from typing import Callable
from typing import Tuple

import pennylane as qml
from pennylane.ops.op_math.controlled import ControlledOp


R_GATES = ('RX', 'RY', 'RZ')

STR2OP = {
    'RX': qml.RX,
    'RY': qml.RY,
    'RZ': qml.RZ,
    'CNOT': qml.CNOT,
    'CRX': qml.CRX,
    'CRY': qml.CRY,
    'CRZ': qml.CRZ,
}


def validate_function_args(
        func: Callable,
        expected_args: list[str]
) -> bool:
    """
    Validate if a function's signature matches the expected arguments.

    Parameters
    ----------
    func : Callable
        The target function to validate.
    expected_args : list of str
        A list of expected argument names.

    Returns
    -------
    bool
        True if the function's signature contains all the expected
        arguments, False otherwise.
    """
    func_signature = inspect.signature(func)
    func_args = list(func_signature.parameters.keys())
    return set(expected_args) == set(func_args)


def get_controlled_gate(
        c_gate: str
) -> Callable:
    """
    Retrieves the controlled gate function based on the
    specified gate name.

    Parameters
    ----------
    c_gate : str
        The name of the controlled gate.

    Returns
    -------
    Callable
        The controlled gate function.

    Raises
    ------
    ValueError
        If the specified gate is not a valid Pennylane controlled gate
        or if the gate attribute does not exist.
    """
    try:
        gate_function = getattr(qml, c_gate)
        if not issubclass(gate_function, ControlledOp) and c_gate != 'CNOT':
            raise ValueError(
                f"Given gate {c_gate} is not a valid Pennylane "
                f"controlled gate."
            )
        return gate_function
    except AttributeError as e:
        raise ValueError(
            f"Invalid controlled gate type: {c_gate}."
        ) from e


def params_n_from_operators(
    op_tuple: Tuple[Tuple[str, Tuple[int]]]
) -> int:
    """
    Count the total number of parameters from a tuple of quantum operators.

    Parameters
    ----------
    op_tuple : Tuple[Tuple[str, Tuple[int]]]
        A tuple of tuples, where each inner tuple contains:
            - operator name (str)
            - operator arguments (Tuple[int])

    Returns
    -------
    params_num : int
        The total number of parameters from the operators.
    """
    return sum(
        1 for op, _ in op_tuple
        if (op in R_GATES) or (op != 'CNOT')
    )


def get_func_from_operators(
    op_tuple: Tuple[Tuple[str, Tuple[int]]]
) -> Callable:
    """
    Create a variational function from a tuple of operators and their
    corresponding wire indices. This function returns a callable that
    applies a sequence of quantum operators to a set of parameters.

    Parameters
    ----------
    op_tuple : tuple of tuples
        A list where each tuple contains:
            - An string representing the operator to be applied.
            - A single integer or a tuple of integers specifying the wires
              the operator acts on.

    Returns
    -------
    callable
        A function that takes a list or array of parameters as input and
        applies the specified operators in sequence.

    Examples
    --------
    >>> operators = (('RX', [0]), ('CNOT, [0, 1]), ('RY, [1]))
    >>> params = [0.5, 1.0]
    >>> variational_func = get_variational_func_from_operators(operators)
    >>> variational_func(params)
    """
    def _variational_func(params):
        rot_counter = 0
        for op, wires in op_tuple:
            operataor = STR2OP.get(op, None)

            if op in R_GATES:
                operataor(params[rot_counter], wires=wires[0])
                rot_counter += 1
            else:
                if op != 'CNOT':
                    operataor(params[rot_counter], wires=wires)
                    rot_counter += 1
                else:
                    operataor(wires=wires)

    return _variational_func
