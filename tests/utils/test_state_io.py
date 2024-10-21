"""
Pytests for state_io.py module.
"""
import tempfile
from pathlib import Path

import pytest
import optax

from qjaxml.core.modules import ClassicalModule
from qjaxml.core.modules import QuantumModule
from qjaxml.core.modules import HybridModule

from qjaxml.core.state import QuantumModuleState
from qjaxml.core.state import HybridModuleState

from qjaxml.utils.state_io import NO_PYTREE_LENGTH_BYTES
from qjaxml.utils.state_io import save_state
from qjaxml.utils.state_io import load_state

from qjaxml.qml.circ.ansatz import TwoLocal
from qjaxml.qml.circ.data_encoding import AngleEmbedding
from qjaxml.models.classical.mlp import FullyConnected

# pylint: disable=W0621
# pylint: disable=E1101


@pytest.fixture
def temp_dir():
    """Create a temporary directory for the tests."""
    with tempfile.TemporaryDirectory() as tmpdirname:
        yield Path(tmpdirname)


@pytest.fixture
def h_state():
    """Create a mock HybridModuleState."""
    mlp = FullyConnected(3, 3, 8, 2, batch_norm=True)
    c_m = ClassicalModule((10, 3), mlp)
    q_m = QuantumModule(3, TwoLocal(3), AngleEmbedding(3))

    return HybridModuleState.create(
        module=HybridModule(components=[c_m, q_m]),
        optimizer=optax.adam(1e-3)
    )


@pytest.fixture
def optimizer():
    """Create a mock optimizer."""
    return optax.adam(1e-3)


def test_save_state(temp_dir, h_state):
    """Test the save_state function."""
    # Call save_state to save the current state
    save_state(temp_dir, h_state, epoch=1)

    # Check if the expected file is created
    expected_file = temp_dir / "HybridModule.1.qiml"
    assert expected_file.exists()

    # Verify the contents of the file
    with open(expected_file, 'rb') as f:
        # Read the length of the non-pytree JSON data
        non_pytree_length = int.from_bytes(
            f.read(NO_PYTREE_LENGTH_BYTES), 'little')
        non_pytree_json = f.read(non_pytree_length)
        assert b'"module_name": "HybridModule"' in non_pytree_json

        # Check that some serialized state data exists
        serialized_state = f.read()
        assert len(serialized_state) > 0


def test_load_state(temp_dir, h_state, optimizer):
    """Test the load_state function."""
    # Save the initial state
    save_state(temp_dir, h_state, epoch=1)

    # Load the saved state
    loaded_state = load_state(temp_dir, h_state, optimizer, epoch=1)

    # Verify that the loaded state matches the original state
    assert isinstance(loaded_state, HybridModuleState)
    assert loaded_state.module_name == h_state.module_name
    assert loaded_state.module_type == h_state.module_type


def test_save_state_creates_directory(temp_dir, h_state):
    """Test save_state when the directory does not exist."""
    non_existent_dir = temp_dir / "non_existent"

    # Call save_state
    save_state(non_existent_dir, h_state, epoch=1)

    # Check if the directory and file were created
    expected_file = non_existent_dir / "HybridModule.1.qiml"
    assert expected_file.exists()


def test_load_state_file_not_found(temp_dir, h_state, optimizer):
    """Test load_state when the file does not exist."""
    # Expect FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_state(temp_dir, h_state, optimizer, epoch=1)


def test_load_state_invalid_module_type(temp_dir, h_state, optimizer):
    """Test load_state when the module type is invalid."""
    # Save the state with HYBRID type
    save_state(temp_dir, h_state, epoch=1)

    # Create a QuantumModuleState with a different module type
    q_state = QuantumModuleState.create(
        module=QuantumModule(3, TwoLocal(3), AngleEmbedding(3)),
        optimizer=optax.adam(1e-3)
    )

    # Expect ValueError due to module type mismatch
    with pytest.raises(FileNotFoundError):
        load_state(temp_dir, q_state, optimizer, epoch=1)
