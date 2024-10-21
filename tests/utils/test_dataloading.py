"""
Pytests for dataloading module.
"""
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np

from qjaxml.utils.dataloading import JaxDataset
from qjaxml.utils.dataloading import JaxDataloader


def test_jax_dataset_initialization():
    """Test the initialization of JaxDataset"""
    # Create sample data
    x = jax.random.normal(jax.random.PRNGKey(0), (10, 3))
    y = jax.random.normal(jax.random.PRNGKey(1), (10, 1))
    dataset = JaxDataset(x, y, jax_device=jax.devices("cpu")[0])

    # Get the device of the Array
    arr_device = list(dataset.arrays[0].devices())[0]

    # Assertions
    assert len(dataset) == 10
    assert arr_device == jax.devices("cpu")[0]

    # Test for mismatched dimensions
    with pytest.raises(AssertionError):
        y_mismatched = jax.random.normal(jax.random.PRNGKey(1), (8, 1))
        JaxDataset(x, y_mismatched)


def test_jax_dataset_methods():
    """Test JaxDataset methods: length, indexing, and data access."""
    # Create sample data
    x = jax.random.normal(jax.random.PRNGKey(0), (10, 3))
    y = jax.random.normal(jax.random.PRNGKey(1), (10, 1))
    dataset = JaxDataset(x, y)

    # Assertions
    assert len(dataset) == 10
    assert jnp.allclose(dataset[0][0], x[0])
    assert jnp.allclose(dataset.data[1], y)


def test_jax_dataloader_initialization():
    """Test the initialization of JaxDataloader"""
    # Create sample data
    x = jax.random.normal(jax.random.PRNGKey(0), (10, 3))
    y = jax.random.normal(jax.random.PRNGKey(1), (10, 1))
    dataset = JaxDataset(x, y)

    # Test with drop_last=True
    dataloader = JaxDataloader(
        dataset, batch_size=2, shuffle=True, drop_last=True)
    assert len(dataloader) == 5

    # Test with drop_last=False
    dataloader = JaxDataloader(
        dataset, batch_size=3, drop_last=False)
    assert len(dataloader) == 4


def test_jax_dataloader_iteration():
    """Test the iteration behavior of JaxDataloader"""
    # Create sample data
    x = jax.random.normal(jax.random.PRNGKey(0), (10, 3))
    y = jax.random.normal(jax.random.PRNGKey(1), (10, 1))
    dataset = JaxDataset(x, y)

    # Test with shuffle=False and drop_last=True
    dataloader = JaxDataloader(
        dataset, batch_size=2, shuffle=False, drop_last=True)
    batches = list(dataloader)
    assert len(batches) == 5
    assert jnp.allclose(batches[0][0], x[:2])

    # Test with shuffle=True and drop_last=False
    dataloader = JaxDataloader(
        dataset, batch_size=4, shuffle=True, drop_last=False)
    batches = list(dataloader)
    assert len(batches) == 3

    # Check that shuffling is applied correctly
    _, key = jax.random.split(jax.random.PRNGKey(42))
    shuffled_indices = jax.random.permutation(
        key, jnp.arange(10)).__array__()
    for i, batch in enumerate(batches):
        expected_indices = shuffled_indices[i * 4: (i + 1) * 4]
        assert jnp.allclose(batch[0], x[expected_indices])


def test_jax_dataloader_to_vmap():
    """Test the to_vmap method of JaxDataloader"""
    # Create sample data
    x = jax.random.normal(jax.random.PRNGKey(0), (64, 3))
    y = jax.random.normal(jax.random.PRNGKey(1), (64, 1))
    dataset = JaxDataset(x, y)

    # Test to_vmap without sharding
    dataloader = JaxDataloader(
        dataset, batch_size=4, shuffle=False)
    stacked_x, stacked_y = dataloader.to_vmap()
    assert stacked_x.shape == (16, 4, 3)
    assert stacked_y.shape == (16, 4, 1)

    # Test to_vmap with sharding
    sharding = NamedSharding(
        Mesh(np.array(jax.devices()), ('i')), P('i'))
    dataloader = JaxDataloader(
        dataset, batch_size=4, shuffle=False, sharding=sharding)
    x_batches, y_batches = dataloader.to_vmap()
    assert x_batches.shape == (1, 16, 4, 3)
    assert y_batches.shape == (1, 16, 4, 1)
