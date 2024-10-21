"""
Module providing serialization functionalities for AGS.
"""
import json
from pathlib import Path
from typing import List
from typing import Dict
from typing import Union
from typing import Any

import pennylane as qml
from qjaxml.qml.ansatz_optimization.tape import OpTape
from qjaxml.qml.ansatz_optimization.tape import OperationsTape
from qjaxml.utils.logging import Logger

logger = Logger("AGS")


OP2STR = {
    qml.RX: "RX",
    qml.RY: "RY",
    qml.RZ: "RZ",
    qml.CNOT: "CNOT",
    qml.CRX: "CRX",
    qml.CRZ: "CRZ",
    qml.CRY: "CRY"
}


STR2OP = {
    v: k for k, v in OP2STR.items()
}


def map_int_str(
    wires: Union[List[int], List[str]]
) -> Union[List[str], List[int]]:
    """
    Converts a list of integers to strings or vice versa based on
    the input type.

    Parameters
    ----------
    wires : Union[List[int], List[str]]
        A list containing either integers or strings.

    Returns
    -------
    Union[List[str], List[int]]
        If `wires` is a list of strings, returns a list of integers.
        If `wires` is a list of integers, returns a list of strings.
    """
    if isinstance(wires[0], str):
        return [int(w) for w in wires]
    return [str(w) for w in wires]


def serialize_tape(
    tape: OperationsTape
) -> Dict[str, Any]:
    """
    Serializes an OperationsTape object into a dictionary.

    Parameters
    ----------
    tape : OperationsTape
        An instance of OperationsTape to serialize.

    Returns
    -------
    Dict[str, Any]
        A dictionary representing the serialized OperationsTape, including
        the number of qubits, mutation rate, and the operation tape.
    """
    return {
        "num_qubits": str(tape.num_qubits),
        "mutation_rate": str(tape.mutation_rate),
        "op_tape": [
            (OP2STR[op], map_int_str(wire))
            for op, wire in tape.op_tape
        ]
    }


def deserialize_tape(
    tape_str: Dict[str, Any]
) -> OperationsTape:
    """
    Deserializes a dictionary into an OperationsTape object.

    Parameters
    ----------
    tape_str : Dict[str, Any]
        A dictionary containing the serialized OperationsTape data.

    Returns
    -------
    OperationsTape
        An OperationsTape object created from the provided dictionary.
    """
    return OperationsTape.from_op_list(
        num_qubits=int(tape_str["num_qubits"]),
        mutation_rate=float(tape_str["mutation_rate"]),
        op_tape=[
            (STR2OP[op], map_int_str(wire))
            for op, wire in tape_str["op_tape"]
        ]
    )


def save_tapes(
    tapes: Union[OperationsTape, List[OperationsTape]],
    path: Path
) -> None:
    """
    Saves one or more OperationsTape objects to a JSON file.

    Parameters
    ----------
    tapes : Union[OperationsTape, List[OperationsTape]]
        A single OperationsTape or a list of OperationsTape objects to save.
    path : Path
        The directory path where the JSON file will be saved.

    Raises
    ------
    IOError
        If an error occurs while attempting to save the tapes.
    """
    # Create save directory if it does not exist
    if not path.is_dir():
        logger.warning(
            f"Output directory {path} does not exist, "
            f"will attempt to create it."
        )
        path.mkdir(parents=True, exist_ok=True)

    if not isinstance(tapes, list):
        tapes = [tapes]

    # Serialize tape(s)
    s_tapes = [serialize_tape(t) for t in tapes]

    file_path = path / 'ags_best_tapes.json'
    try:
        with open(file_path, 'w', encoding="utf-8") as f:
            json.dump(s_tapes, f)
    except IOError as e:
        raise IOError(
            "An error occurred while saving the tapes."
        ) from e

    # Log the successs
    logger.success(f"Saved best operations tapes: {file_path}")


def load_tapes(
    path: Path
) -> Union[OpTape, List[OpTape]]:
    """
    Loads one or more OperationsTape objects from a JSON file.

    Parameters
    ----------
    path : Path
        The directory path where the JSON file is located.

    Returns
    -------
    Union[OperationsTape, List[OperationsTape]]
        A list of OperationsTape objects if the JSON file contains
        multiple tapes, or a single OperationsTape object if only
        one is loaded.
    """
    # Check if load directory exists
    if not Path(path).is_dir():
        logger.warning(
            f"Provided tapes loading directory {path} "
            f"does not exist, skipping load."
        )
        return 0

    # Load the tapes
    file_path = path / "ags_best_tapes.json"
    with open(file_path, 'r', encoding="utf-8") as f:
        s_tapes = json.load(f)

    # Deserialize tape(s)
    d_tapes = [deserialize_tape(t) for t in s_tapes]

    logger.success(f"Loaded operations tapes file {file_path}.")

    return d_tapes
