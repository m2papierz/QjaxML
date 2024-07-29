"""
Module providing utilities for quantum circuit functionalities.
"""
import inspect
from typing import Callable

import pennylane as qml
from pennylane.ops.op_math.controlled import ControlledOp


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
