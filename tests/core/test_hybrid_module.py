"""
Pytests for HybridModule class.
"""
import pytest

import jax
import jax.numpy as jnp

from qjaxml.core.modules import QuantumModule
from qjaxml.core.modules import ClassicalModule
from qjaxml.core.modules import HybridModule
from qjaxml.core.state import HybridModuleState
from qjaxml.core.parameters import Updates

from qjaxml.models.classical.mlp import FullyConnected
from qjaxml.qml.circ.ansatz import TwoLocal
from qjaxml.qml.circ.data_encoding import AngleEmbedding
from qjaxml.utils.mixed_precision import DEFAULT_AMP_POLICY

# pylint: disable=W0621


@pytest.fixture
def x():
    """Test data for model inference."""
    init_rng = jax.random.PRNGKey(0)
    return jax.random.normal(
        init_rng, shape=(10, 10), dtype=jnp.float32)


def c_module(inputs, outputs):
    """Test classical module."""
    flax_module = FullyConnected(
        in_features=inputs,
        out_features=outputs,
        layer_size=5,
        num_layers=2,
        batch_norm=True
    )

    return ClassicalModule(
        input_shape=(10, inputs),
        flax_module=flax_module
    )


def q_module(inputs, outputs):
    """Test quantum module."""
    return QuantumModule(
        num_qubits=inputs,
        ansatz=TwoLocal(inputs),
        feature_map=AngleEmbedding(inputs),
        num_measurements=outputs
    )


def test_hybrid_module_sequential(x):
    """Test sequential hybrid module forward pass."""
    # Instantiate the module components
    c_m1 = c_module(inputs=10, outputs=5)
    c_m2 = c_module(inputs=5, outputs=3)
    q_m1 = q_module(inputs=5, outputs=5)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(
        components=[c_m1, q_m1, c_m2])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params, batch_stats=batch_stats, x=x)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 3)


def test_hybrid_module_parallel(x):
    """Test parallel hybrid module forward pass."""
    # Instantiate the module components
    c_m = c_module(inputs=10, outputs=5)
    q_m = q_module(inputs=10, outputs=5)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(components=[[q_m, c_m]])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params, batch_stats=batch_stats, x=x)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 5)


def test_hybrid_module_sequential_parallel(x):
    """Test hybrid module with sequential followed by parallel components."""
    # Instantiate the module components
    c_m1 = c_module(inputs=10, outputs=5)
    c_m2 = c_module(inputs=5, outputs=3)
    q_m1 = q_module(inputs=5, outputs=3)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(
        components=[c_m1, [q_m1, c_m2]])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params, batch_stats=batch_stats, x=x)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 3)


def test_hybrid_module_parallel_sequential(x):
    """Test hybrid module with parallel followed by sequential components."""
    # Instantiate the module components
    c_m1 = c_module(inputs=10, outputs=5)
    c_m2 = c_module(inputs=5, outputs=3)
    q_m1 = q_module(inputs=10, outputs=5)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(
        components=[[q_m1, c_m1], c_m2])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params, batch_stats=batch_stats, x=x)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 3)


def test_hybrid_module_forward_pass_training(x):
    """Test hybrid module forward pass with training flag enabled."""
    # Instantiate the module components
    c_m1 = c_module(inputs=10, outputs=5)
    q_m1 = q_module(inputs=5, outputs=3)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(
        components=[c_m1, q_m1])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params,
        batch_stats=batch_stats,
        x=x,
        c_training=True)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 3)
    for arr in jax.tree_util.tree_leaves(updates):
        assert any(arr != 0)
        assert any(arr != 1)


def test_serial_hybrid_module_return_probs(x):
    """
    Test hybrid serial module with quantum module returning
    correctly the probabilities.
    """
    # Instantiate the module components
    c_m1 = c_module(inputs=10, outputs=5)
    q_m1 = q_module(inputs=5, outputs=3)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(
        components=[c_m1, q_m1])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params,
        batch_stats=batch_stats,
        x=x,
        q_return_probs=True)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 2 ** 5)


def test_parallel_hybrid_return_probs_wrong(x):
    """
    Test returning quantum probabilities deactivation due to wrong
    placement of quantum module
    """
    # Instantiate the module components
    c_m1 = c_module(inputs=10, outputs=5)
    c_m2 = c_module(inputs=5, outputs=3)
    q_m1 = q_module(inputs=10, outputs=5)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(
        components=[[q_m1, c_m1], c_m2])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params,
        batch_stats=batch_stats,
        x=x,
        q_return_probs=True)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 3)


def test_parallel_hybrid_return_probs_correct(x):
    """
    Test hybrid parallel module with quantum module returning
    correctly the probabilities.
    """
    # Instantiate the module components
    c_m1 = c_module(inputs=10, outputs=5)
    q_m1 = q_module(inputs=10, outputs=5)
    q_m2 = q_module(inputs=5, outputs=3)

    # Instantiate the hybrid module and its parameters
    hybrid_module = HybridModule(
        components=[[q_m1, c_m1], q_m2])
    params, batch_stats, _ = HybridModuleState.init_parameters(
        hybrid_module, random_seed=0, amp_policy=DEFAULT_AMP_POLICY)

    # Call the module
    output, updates = hybrid_module(
        params=params,
        batch_stats=batch_stats,
        x=x,
        q_return_probs=True)

    # Assertions
    assert isinstance(output, jax.Array)
    assert isinstance(updates, Updates)
    assert output.shape == (10, 2 ** 5)
