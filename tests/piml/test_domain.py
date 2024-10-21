"""
Pytests for Domain class.
"""
import jax
import jax.numpy as jnp

from qjaxml.piml.domain import Domain


def test_domain_creation():
    """Test the initialization of the Domain class."""
    # Test default initialization
    domain = Domain()
    assert domain.N == (32, 32)
    assert domain.dx == (1.0, 1.0)

    # Test custom initialization
    domain = Domain(N=(64, 64), dx=(0.5, 0.5))
    assert domain.N == (64, 64)
    assert domain.dx == (0.5, 0.5)


def test_domain_size():
    """Test the calculation of the physical size of the domain."""
    domain = Domain(N=(10, 20), dx=(1.0, 2.0))
    assert domain.size == [10.0, 40.0]


def test_domain_ndim():
    """Test the determination of the number of dimensions of the domain."""
    domain = Domain(N=(10, 20))
    assert domain.ndim == 2

    domain = Domain(N=(10,))
    assert domain.ndim == 1

    domain = Domain(N=(10, 20, 30))
    assert domain.ndim == 3


def test_cell_volume():
    """ Test the calculation of the volume of a single grid cell."""
    domain = Domain(dx=(0.5, 0.5))
    assert domain.cell_volume == 0.25

    domain = Domain(dx=(2.0, 3.0, 4.0))
    assert domain.cell_volume == 24.0


def test_origin():
    """Test the calculation of the origin of the domain in coordinate space."""
    domain = Domain(N=(10, 20))
    expected_origin = jnp.zeros((2,))
    assert jnp.allclose(domain.origin, expected_origin)

    domain = Domain(N=(10, 20, 30))
    expected_origin = jnp.zeros((3,))
    assert jnp.allclose(domain.origin, expected_origin)


def test_spatial_axis():
    """Test the calculation of the spatial axis of the domain."""
    domain = Domain(N=(4,), dx=(1.0,))

    expected_axis = [jnp.array([-1.5, -0.5, 0.5, 1.5])]
    piml_axis = domain.spatial_axis

    assert len(piml_axis) == len(expected_axis)
    assert all(
        jnp.allclose(res, exp)
        for res, exp in zip(piml_axis, expected_axis)
    )


def test_grid():
    """Test the generation of the multidimensional grid."""
    domain = Domain(N=(2, 2), dx=(1.0, 1.0))
    expected_grid = jnp.array([
        [[-0.5, -0.5], [-0.5, 0.5]],
        [[0.5, -0.5], [0.5, 0.5]]
    ])
    assert jnp.allclose(domain.grid, expected_grid)


def test_boundary_sampler_on_bounds():
    """
    Test that boundary_sampler generates points on the
    boundary of the domain.
    """
    domain = Domain(N=(10, 10), dx=(0.1, 0.1))
    key = jax.random.PRNGKey(0)
    boundary_sampler = domain.boundary_sampler
    samples = boundary_sampler(key, 100)

    half_size = jnp.asarray(domain.size) / 2

    # Ensure that at least one dimension is exactly on the boundary,
    # while others are within bounds
    on_boundary = jnp.any(
        jnp.isclose(samples, -half_size, atol=1e-5) |
        jnp.isclose(samples, half_size, atol=1e-5), axis=-1
    )
    assert jnp.all(on_boundary)

    within_bounds = jnp.all(
        samples >= -half_size, axis=-1) & jnp.all(
            samples <= half_size, axis=-1)
    assert jnp.all(within_bounds)


def test_sampler_functions_output_shapes():
    """Test that the samplers return arrays with the correct shapes."""
    domain = Domain(N=(10, 10), dx=(0.1, 0.1))
    key = jax.random.PRNGKey(0)

    domain_sampler = domain.domain_sampler
    boundary_sampler = domain.boundary_sampler

    domain_samples = domain_sampler(key, 10)
    boundary_samples = boundary_sampler(key, 10)

    assert domain_samples.shape == (10, domain.ndim)
    assert boundary_samples.shape == (10, domain.ndim)


def test_domain_sampler_within_bounds():
    """Test that domain sampler generates points within the domain bounds."""
    domain = Domain(N=(10, 10), dx=(0.1, 0.1))
    key = jax.random.PRNGKey(0)
    domain_sampler = domain.domain_sampler
    samples = domain_sampler(key, 100)

    # The bounds for the domain in each dimension should
    # be [-size/2, size/2]
    half_size = jnp.asarray(domain.size) / 2

    assert jnp.all(samples >= -half_size)
    assert jnp.all(samples <= half_size)
