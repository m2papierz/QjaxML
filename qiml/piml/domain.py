"""
Module providing the Domain class.
"""
from functools import reduce

from typing import Tuple
from typing import List

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class Domain:
    """
    Represents a rectangular domain in a multidimensional space.

    Attributes
    ----------
    N : Tuple[int]
        The shape of the domain, representing the number of grid points along
        each spatial dimension.
    dx : Tuple[float]
        The spacing between grid points in each spatial dimension,
        representing the unit of measure.
    """
    N: Tuple[int] = struct.field(default=(32, 32), pytree_node=False)
    dx: Tuple[float] = struct.field(default=(1.0, 1.0), pytree_node=False)

    @property
    def size(self) -> List[float]:
        """
        Return the physical length of each side of the domain.

        Returns
        -------
        List[float]
            A list containing the lengths of the domain sides along
            each spatial dimension.
        """
        return list(map(
            lambda x: x[0] * x[1], zip(self.N, self.dx)
        ))

    @property
    def ndim(self) -> int:
        """Return the number of dimensions of the domain."""
        return len(self.N)

    @property
    def cell_volume(self) -> float:
        """The volume of a single grid cell."""
        return reduce(lambda x, y: x * y, self.dx)

    @property
    def origin(self):
        """Return the origin of the domain in coordinate space."""
        return jnp.zeros((self.ndim,))

    @property
    def spatial_axis(self) -> jax.Array:
        """
        Return the spatial axis of the domain.

        Returns
        -------
        jax.Array
            A list of arrays, each representing the coordinate values
            along one spatial dimension.
        """
        def _make_axis(n, delta):
            if n % 2 == 0:
                return jnp.arange(0, n) * delta - delta * n / 2
            return jnp.arange(0, n) * delta - delta * (n - 1) / 2

        return [
            ax - jnp.mean(ax)
            for ax in [
                _make_axis(n, delta)
                for n, delta in zip(self.N, self.dx)
            ]
        ]

    @property
    def grid(self) -> jax.Array:
        """
        Generates and returns a multidimensional grid of spatial coordinates.

        The grid has the shape `(Nx, Ny, Nz, ..., num_axis)`, where `Nx`, `Ny`,
        `Nz`, etc., are the sizes of the spatial axes, and `num_axis` is the
        number of spatial dimensions. Each element of the grid at position
        `[x1, x2, x3, ..., :]` is a coordinate vector representing the spatial
        position corresponding to the indices `x1`, `x2`, `x3`, etc.

        For example, in a 3D space with axes `x`, `y`, and `z`, the grid will
        have the shape `(Nx, Ny, Nz, 3)`, where the last dimension holds the
        `(x, y, z)` coordinates.

        Returns:
        --------
        jax.Array
            A multidim array representing the grid of spatial positions.
        """
        def _make_grid_from_axis(axis):
            return jnp.stack(
                arrays=jnp.meshgrid(*axis, indexing="ij"),
                axis=-1
            )
        return _make_grid_from_axis(self.spatial_axis)

    @property
    def boundary_sampler(self):
        """
        Returns a function that samples points on the boundary of
        the domain. It takes a random seed and the number of samples
        to generate, returning a list of boundary points.

        Returns
        -------
        Callable
            A function that accepts a `jax.random.PRNGKey` seed and an
            integer number of samples, and returns an array of sampled
            points within the domain.

        Examples
        --------
        >>> domain = Domain((10, 10), (0.1, 0.1))
        >>> boundary_sampler = domain.boundary_sampler
        >>> boundary_sampler(jax.random.PRNGKey(0), 10)
        Array([[-0.02072918,  0.5       ],
            [-0.5       ,  0.49063694],
            [-0.18872023, -0.5       ],
            [ 0.31801188, -0.5       ],
            [-0.1319474 , -0.5       ],
            [ 0.5       , -0.36944878],
            [ 0.5       ,  0.46956718],
            [ 0.4608934 , -0.5       ],
            [-0.09031796,  0.5       ],
            [-0.5       ,  0.40659428]], dtype=float32)
        """
        def sample(key) -> jax.Array:
            # Split the key into three parts for generating random values
            keys = jax.random.split(key, 3)

            # Generate a random value for one dimension, scaled to the
            # range [-1, 1]
            first = 2 * jnp.expand_dims(
                jax.random.uniform(keys[0]), 0) - 1

            # For the remaining dimensions, generate boundary values (-1 or 1)
            # using a Bernoulli distribution
            others = 2 * jax.random.bernoulli(
                keys[1], shape=(self.ndim - 1, )) - 1

            # Concatenate the generated values to form a sample point and
            # randomly permute the dimensions
            sample = jnp.concatenate([first, others]).astype(jnp.float32)
            random_perm = jax.random.permutation(keys[2], sample)

            # Scale the sample by the size of the domain to get the
            # final boundary point
            return random_perm * jnp.asarray(self.size) / 2

        def sampler_func(key, num_samples: int) -> jax.Array:
            # Generate multiple samples by splitting the key and
            # vectorizing the sample function
            return jax.vmap(sample)(
                jax.random.split(key, num_samples))

        # Return the function that generates the samples on the boundary
        return sampler_func

    @property
    def domain_sampler(self):
        """
        Returns a function that samples points from within the domain. It takes
        a random seed and the number of samples to generate, returning an array
        of points located inside the domain.

        Returns
        -------
        Callable
            A function that accepts a `jax.random.PRNGKey` seed and an integer
            number of samples, and returns an array of sampled points within
            the domain.

        Examples
        --------
        >>> domain = Domain((10, 10), (0.1, 0.1))
        >>> domain_sampler = domain.domain_sampler
        >>> domain_sampler(jax.random.PRNGKey(0), 10)
        Array([[ 0.06298566,  0.35970068],
            [-0.20049798,  0.05455852],
            [ 0.33402848, -0.04824698],
            [ 0.27945423,  0.2805649 ],
            [ 0.49464726,  0.3473643 ],
            [-0.16299951, -0.27665186],
            [-0.06442916,  0.04995835],
            [ 0.05011427, -0.17267668],
            [-0.39805043, -0.05386746],
            [ 0.46900105,  0.21520817]], dtype=float32)
        """
        def sample(key) -> jax.Array:
            # Generate a random point uniformly in the range [-1, 1]
            # for each dimension
            sample = 2 * jax.random.uniform(
                key, shape=(self.ndim, )) - 1

            # Scale the random point to the domain size
            return sample * jnp.asarray(self.size) / 2

        def sampler_func(key, num_samples: int) -> jax.Array:
            # Generate multiple samples by splitting the key and
            # vectorizing the sample function
            return jax.vmap(sample)(
                jax.random.split(key, num_samples))

        # Return the function that generates multiple samples inside the domain
        return sampler_func
