"""
Tests for AnsatzGeneticSearch functionalities.
"""
import json
import tempfile
from pathlib import Path

import pytest

import jax
import jax.numpy as jnp
import pennylane as qml

from qjaxml.qml.ansatz_optimization.metaheuristic import _domination
from qjaxml.qml.ansatz_optimization.metaheuristic import _compute_fitness
from qjaxml.qml.ansatz_optimization.tape import OperationsTape

from qjaxml.qml.ansatz_optimization.serialization import serialize_tape
from qjaxml.qml.ansatz_optimization.serialization import deserialize_tape
from qjaxml.qml.ansatz_optimization.serialization import save_tapes
from qjaxml.qml.ansatz_optimization.serialization import load_tapes
from qjaxml.qml.ansatz_optimization.serialization import map_int_str
from qjaxml.qml.ansatz_optimization.serialization import OP2STR

# pylint: disable=W0621
# pylint: disable=W1114


@pytest.fixture
def test_op_tape():
    """Test OperationsTape instance."""
    # Instantiate the OperationsTape from an known operations list
    return OperationsTape.from_op_list(
        num_qubits=5, mutation_rate=0.2, op_tape=[
            (qml.CRY, [1, 3]),
            (qml.RX, [0]),
            (qml.CNOT, [0, 1]),
            (qml.RY, [1]),
            (qml.RZ, [4]),
            (qml.CRZ, [0, 1]),
            (qml.RZ, [3])
        ])


@pytest.fixture
def temp_dir():
    """Create a temporary directory for the tests."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        yield Path(tmpdirname)


def test_domination():
    """Test metaheuristic domination function."""
    # Create some mock objectives
    obj1 = jnp.array([1.0, 2.0, 3.0])
    obj2 = jnp.array([2.0, 3.0, 4.0])
    obj3 = jnp.array([1.0, 1.0, 4.0])

    # Assertions
    assert _domination(obj1, obj2) == jnp.array(True)
    assert _domination(obj2, obj1) == jnp.array(False)
    assert _domination(obj1, obj3) == jnp.array(False)
    assert _domination(obj3, obj2) == jnp.array(True)


def test_compute_fitness():
    """Test metaheuristic fitness computation function."""
    # Create some mock objectives
    objectives = jnp.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
        [1.5, 2.5],
        [2.5, 3.5]
    ])

    fitness = _compute_fitness(objectives)

    assert isinstance(fitness, jax.Array)
    assert fitness.shape == (5,)
    # The first individual should be fitter than the second
    assert fitness[0] < fitness[1]
    # The third individual should be less fit than the fourth
    assert fitness[2] > fitness[3]


def test_tape_from_op_list():
    """Test instantiating OperationsTape from operations list."""
    # Create an exemplary operations list
    op_tape = [
        (qml.RX, [0]),
        (qml.CNOT, [0, 1]),
        (qml.RY, [1]),
        (qml.CRZ, [0, 1])
    ]

    # Instantiate the OperationsTape from an exemplary tape
    tape_instance = OperationsTape.from_op_list(
        num_qubits=3, mutation_rate=0.2, op_tape=op_tape)

    # Assertions
    assert tape_instance.num_qubits == 3
    assert tape_instance.mutation_rate == 0.2
    assert tape_instance.num_r_gates == 2
    assert tape_instance.num_c_gates == 2
    assert tape_instance.num_params == 3
    assert tape_instance.op_tape == op_tape


def test_random_tape():
    """Test random OperationsTape instantiation."""
    # Instantiate the tape
    op_tape = OperationsTape(num_qubits=5)

    # Recreate the tape from the op_list
    op_tape_ = OperationsTape.from_op_list(
        num_qubits=op_tape.num_qubits,
        mutation_rate=op_tape.mutation_rate,
        op_tape=op_tape.op_tape
    )

    # Knowing that `from_op_list()` method works well above,
    # we can use it to ensure that fields are calculated
    # correctly during the random tape generation
    assert op_tape.num_qubits == op_tape_.num_qubits
    assert op_tape.mutation_rate == op_tape_.mutation_rate
    assert op_tape.num_r_gates == op_tape_.num_r_gates
    assert op_tape.num_c_gates == op_tape_.num_c_gates
    assert op_tape.num_params == op_tape_.num_params
    assert op_tape.op_tape == op_tape_.op_tape


def test_mutate_tape():
    """Test OperationsTape mutation."""
    # Instantiate the tape and mutate it
    op_tape = OperationsTape(num_qubits=5)
    m_tape = op_tape.mutate_tape()

    # Recreate the mutated tape from the op_list
    m_tape_ = OperationsTape.from_op_list(
        num_qubits=m_tape.num_qubits,
        mutation_rate=m_tape.mutation_rate,
        op_tape=m_tape.op_tape
    )

    # Knowing that `from_op_list()` method works well above
    # we can use it to ensure that fields are calculated
    # correctly during the mutation
    assert m_tape.num_qubits == m_tape_.num_qubits
    assert m_tape.mutation_rate == m_tape_.mutation_rate
    assert m_tape.num_r_gates == m_tape_.num_r_gates
    assert m_tape.num_c_gates == m_tape_.num_c_gates
    assert m_tape.num_params == m_tape_.num_params
    assert m_tape.op_tape == m_tape_.op_tape


def test_serialize_tape(test_op_tape):
    """Test tape serialization"""
    s_tape = serialize_tape(test_op_tape)

    assert isinstance(s_tape, dict)
    assert s_tape["num_qubits"] == str(test_op_tape.num_qubits)
    assert s_tape["mutation_rate"] == str(test_op_tape.mutation_rate)
    assert len(s_tape["op_tape"]) == len(test_op_tape.op_tape)
    for (o_s, w_s), (o, w) in zip(s_tape["op_tape"], test_op_tape.op_tape):
        assert o_s in ["RX", "RY", "RZ", "CNOT", "CRX", "CRZ", "CRY"]
        assert OP2STR[o] == o_s
        assert map_int_str(w_s) == w


def test_deserialize_tape(test_op_tape):
    """Test tape deserialization."""
    serialized = serialize_tape(test_op_tape)
    d_tape = deserialize_tape(serialized)

    assert isinstance(d_tape, OperationsTape)
    assert d_tape.num_qubits == test_op_tape.num_qubits
    assert d_tape.mutation_rate == test_op_tape.mutation_rate
    assert len(d_tape.op_tape) == len(test_op_tape.op_tape)
    for (o1, w1), (o2, w2) in zip(d_tape.op_tape, test_op_tape.op_tape):
        assert o1 == o2
        assert w1 == w2


def test_serialize_deserialize_equivalence(test_op_tape):
    """
    Test that the serialization followed by deserialization
    returns an equivalent OperationsTape object.
    """
    s_tape = serialize_tape(test_op_tape)
    d_tape = deserialize_tape(s_tape)

    assert d_tape.num_qubits == test_op_tape.num_qubits
    assert d_tape.mutation_rate == test_op_tape.mutation_rate
    assert d_tape.op_tape == test_op_tape.op_tape


def test_save_tapes(temp_dir, test_op_tape):
    """Test saving a single OperationsTape."""
    # Save the sample tape
    save_tapes(test_op_tape, temp_dir)

    # Verify that the file was created
    expected_file = temp_dir / "ags_best_tapes.json"
    assert expected_file.exists()

    # Verify the contents of the file
    with open(expected_file, 'r', encoding='utf-8') as f:
        saved_tapes = json.load(f)

    print(saved_tapes[0]["op_tape"])

    assert len(saved_tapes) == 1
    assert saved_tapes[0]["num_qubits"] == "5"
    assert saved_tapes[0]["mutation_rate"] == "0.2"
    assert saved_tapes[0]["op_tape"] == [
        ['CRY', ['1', '3']],
        ['RX', ['0']],
        ['CNOT', ['0', '1']],
        ['RY', ['1']],
        ['RZ', ['4']],
        ['CRZ', ['0', '1']],
        ['RZ', ['3']]
    ]


def test_load_tapes(temp_dir, test_op_tape):
    """Test loading a single OperationsTape."""
    # Save the sample tape first
    save_tapes(test_op_tape, temp_dir)

    # Load the tape back
    loaded_tapes = load_tapes(temp_dir)

    assert isinstance(loaded_tapes, list)
    assert len(loaded_tapes) == 1

    assert loaded_tapes[0].num_qubits == test_op_tape.num_qubits
    assert loaded_tapes[0].mutation_rate == test_op_tape.mutation_rate
    assert loaded_tapes[0].op_tape == test_op_tape.op_tape


def test_save_multiple_tapes(temp_dir, ):
    """Test saving multiple OperationsTapes."""
    # Create tapes for testing
    tape1 = OperationsTape(
        num_qubits=3, mutation_rate=0.2,
        op_tape=[(qml.RY, [1]), (qml.CRX, [0, 2])])
    tape2 = OperationsTape(
        num_qubits=2, mutation_rate=0.15,
        op_tape=[(qml.RY, [1]), (qml.CRX, [0, 2])])

    # Save both tapes
    save_tapes([tape1, tape2], temp_dir)

    # Verify that the file was created
    expected_file = temp_dir / "ags_best_tapes.json"
    assert expected_file.exists()

    # Verify the contents of the file
    with open(expected_file, 'r', encoding='utf-8') as f:
        saved_tapes = json.load(f)

    assert len(saved_tapes) == 2
    assert saved_tapes[0]["num_qubits"] == "3"
    assert saved_tapes[0]["mutation_rate"] == "0.2"
    assert saved_tapes[1]["num_qubits"] == "2"
    assert saved_tapes[1]["mutation_rate"] == "0.15"


def test_load_multiple_tapes(temp_dir):
    """Test loading multiple OperationsTapes."""
    # Create tapes for testing
    tape1 = OperationsTape(
        num_qubits=3, mutation_rate=0.2,
        op_tape=[(qml.RY, [1]), (qml.CRX, [0, 2])])
    tape2 = OperationsTape(
        num_qubits=2, mutation_rate=0.15,
        op_tape=[(qml.RY, [1]), (qml.CRX, [0, 2])])

    # Save both tapes
    save_tapes([tape1, tape2], temp_dir)

    # Load the tapes back
    loaded_tapes = load_tapes(temp_dir)

    assert isinstance(loaded_tapes, list)
    assert len(loaded_tapes) == 2

    loaded_tape1 = loaded_tapes[0]
    loaded_tape2 = loaded_tapes[1]

    assert loaded_tape1.num_qubits == tape1.num_qubits
    assert loaded_tape1.mutation_rate == tape1.mutation_rate
    assert loaded_tape1.op_tape == tape1.op_tape

    assert loaded_tape2.num_qubits == tape2.num_qubits
    assert loaded_tape2.mutation_rate == tape2.mutation_rate
    assert loaded_tape2.op_tape == tape2.op_tape


def test_save_tapes_creates_directory(temp_dir, test_op_tape):
    """Test save_tapes when the directory does not exist."""
    non_existent_dir = temp_dir / "non_existent"

    # Save the tape, which should create the directory
    save_tapes(test_op_tape, non_existent_dir)

    # Verify the directory and file were created
    expected_file = non_existent_dir / "ags_best_tapes.json"
    assert expected_file.exists()


def test_load_tapes_file_not_found(temp_dir):
    """Test loading tapes when the file does not exist."""
    # Expect an IOError since there is no 'ags_best_tapes.json' file
    with pytest.raises(IOError):
        load_tapes(temp_dir)
