"""
Module providing data loading utilities.
"""
from typing import Sequence
from typing import Optional

import jax
import jax.numpy as jnp
from jaxlib.xla_extension import Device
from jax.sharding import NamedSharding


class JaxDataset:
    """
    A dataset class for handling and transferring JAX arrays
    to a specified device.

    Parameters
    ----------
    *arrays : jax.Array
        Variable number of JAX arrays, all of which must have the
        same first dimension.
    jax_device : Optional[Device]
        The device to which the arrays should be transferred,
        by default jax.devices("cpu")[0].
    """
    def __init__(
        self,
        *arrays: jax.Array,
        jax_device: Optional[Device] = jax.devices("cuda")[0]
    ):
        # Ensure all arrays have the same first dimension
        assert all(a.shape[0] == arrays[0].shape[0] for a in arrays), \
            "All arrays must have the same first dimension."
        self.arrays = tuple(arrays)

        # Transfer arrays to the specified device
        self.arrays = tuple(jax.device_put(a, jax_device) for a in arrays)
        self.device = jax_device

    @property
    def data(self):
        """Returns the tuple of JAX arrays with x and y data."""
        return self.arrays

    def __len__(self):
        return self.arrays[0].shape[0]

    def __getitem__(self, index):
        return jax.tree.map(
            lambda x: x[index], self.arrays)


class JaxDataloader:
    """
    A dataloader class for batching and optionally shuffling a JaxDataset.

    Parameters
    ----------
    dataset : JaxDataset
        The dataset to load.
    batch_size : int, optional
        The number of samples per batch (default is 1).
    shuffle : bool, optional
        Whether to shuffle the data at the start of each epoch,
        default is False.
    drop_last : bool, optional
        Whether to drop the last incomplete batch (default is False).
    sharding : NamedSharding
        The sharding configuration specifying how to distribute
        the data across devices.
    """
    def __init__(
        self,
        dataset: JaxDataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        sharding: Optional[NamedSharding] = None
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._sharding = sharding

        self.key = jax.random.PRNGKey(42)
        self.indices = jnp.arange(len(dataset))

    def _next_key(self):
        """Generates a new random key."""
        self.key, subkey = jax.random.split(self.key)
        return subkey

    def _epoch_iterator(
        self,
        data: JaxDataset,
        indices: Sequence[int]
    ):
        """
        Creates an iterator over the dataset for one epoch.

        Parameters
        ----------
        data : JaxDataset
            The dataset to iterate over.
        indices : Sequence[int]
            The indices to use for the iteration.

        Yields
        ------
        tuple of jax.Array
            Batches of the dataset.
        """
        for i in range(0, len(indices), self.batch_size):
            idx = indices[i: i + self.batch_size]
            yield data[idx]

    def __iter__(self):
        if self.shuffle:
            indices = jax.random.permutation(
                self._next_key(), self.indices).__array__()
        else:
            indices = self.indices

        if self.drop_last:
            indices = indices[
                :len(self.indices) - len(self.indices) % self.batch_size
            ]

        return self._epoch_iterator(self.dataset, indices)

    def __len__(self):
        residue = int(not self.drop_last)
        return len(self.indices) // self.batch_size + residue

    def to_vmap(self) -> tuple[jax.Array]:
        """
        Converts the entire dataloader to a tuple of stacked arrays.

        Returns
        -------
        tuple of jax.Array
            The dataset converted to a tuple of stacked arrays.
        """
        if not self._sharding:
            return tuple(jnp.stack(b) for b in zip(*list(self)))
        else:
            # Extract batches of (x, y) from the dataloader
            x_batches, y_batches = zip(*list(self))
            x_batches = jnp.stack(x_batches, axis=0)
            y_batches = jnp.stack(y_batches, axis=0)

            # Calculate size per device
            n_devices = len(self._sharding.device_set)
            per_device_size = x_batches.shape[0] // n_devices

            # Reshape for sharding
            x_batches = x_batches.reshape(
                n_devices, per_device_size, *x_batches.shape[1:])
            y_batches = y_batches.reshape(
                n_devices, per_device_size, *y_batches.shape[1:])

            # Distribute the array across the devices
            x_batches = jax.device_put(x_batches, self._sharding)
            y_batches = jax.device_put(y_batches, self._sharding)

            return x_batches, y_batches
