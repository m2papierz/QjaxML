"""
Pytests for GridField class.
"""
import pytest

import jax.numpy as jnp
from qjaxml.piml.domain import Domain
from qjaxml.piml.fields import GridField

from qjaxml.piml.operators.functional import compose
from qjaxml.piml.operators.functional import sum_over_dims

# pylint: disable=W0621
# pylint: disable=E1101
# pylint: disable=W0104
# pylint: disable=E1130


@pytest.fixture
def domain():
    """Test domain instance."""
    return Domain((32, 32))


@pytest.fixture
def grid_values():
    """Test domain instance."""
    return jnp.full(
        shape=(32, 32, 3),
        fill_value=2.0,
        dtype=jnp.float32
    )


def test_from_grid(domain, grid_values):
    """Test GridField instantiation from the grid values."""
    u = GridField.from_grid(
        values=grid_values, domain=domain)

    assert u.domain == domain
    assert jnp.array_equal(u.values, grid_values)


def test_properties(domain, grid_values):
    """Test GridField properties."""
    u_real = GridField(
        values=grid_values, domain=domain)
    u_complex = GridField(
        values=jnp.ones((32, 32, 3), dtype=jnp.complex64),
        domain=domain
    )

    assert u_real.dims == 3
    assert u_complex.is_complex
    assert u_real.is_real
    assert not u_real.is_complex


def test_empty(domain):
    """Test instantiation of empty GridField."""
    field = GridField.empty(domain=domain, dims=2)

    assert isinstance(field, GridField)
    assert field.values.shape == (32, 32, 2)
    assert jnp.all(field.values == 0)


def test_on_grid(domain, grid_values):
    """Test on_grid() method."""
    field = GridField(
        values=grid_values, domain=domain)

    assert jnp.array_equal(field.on_grid(), grid_values)


def test_update_values(domain, grid_values):
    """Test updateing the field values."""
    u = GridField(values=grid_values, domain=domain)
    new_values = jnp.ones((32, 32, 3)) * 2
    updated_field = u.update_values(new_values)

    assert jnp.array_equal(updated_field.values, new_values)
    assert jnp.array_equal(u.values, grid_values)


def test_getitem(domain, grid_values):
    """Test indexing funtionality."""
    values = jnp.ones((10, 32, 32, 1))
    field = GridField(
        values=values, domain=domain)
    field_no_batch = GridField(
        values=grid_values, domain=domain)

    assert field[5].values.shape == (32, 32, 1)
    assert jnp.array_equal(field[5].values, jnp.ones((32, 32, 1)))
    with pytest.raises(IndexError):
        field_no_batch[0]


def test_add(domain, grid_values):
    """Test addition operator for GridField."""
    u1 = GridField(values=grid_values, domain=domain)
    u2 = GridField(values=grid_values, domain=domain)

    # Operation asserts
    assert jnp.all((u1 + u2).on_grid() == u1.on_grid() + u2.on_grid())
    assert jnp.all((u1 + 2.0).on_grid() == u1.on_grid() + 2.0)
    assert jnp.all((2.0 + u1).on_grid() == u1.on_grid() + 2.0)
    assert jnp.all((u1 + jnp.array([2.0])).on_grid() == u1.on_grid() + 2.0)
    assert jnp.all((jnp.array([2.0]) + u1).on_grid() == u1.on_grid() + 2.0)


def test_sub(domain, grid_values):
    """Test subtraction operator for GridField."""
    u1 = GridField(values=grid_values, domain=domain)
    u2 = GridField(values=grid_values, domain=domain)

    # Operation asserts
    assert jnp.all((u1 - u2).on_grid() == u1.on_grid() - u2.on_grid())
    assert jnp.all((u1 - 2.0).on_grid() == u1.on_grid() - 2.0)
    assert jnp.all((2.0 - u1).on_grid() == 2.0 - u1.on_grid())
    assert jnp.all((u1 - jnp.array([2.0])).on_grid() == u1.on_grid() - 2.0)
    assert jnp.all((jnp.array([2.0]) - u1).on_grid() == 2.0 - u1.on_grid())


def test_mul(domain, grid_values):
    """Test multiplication operator for GridField."""
    u1 = GridField(values=grid_values, domain=domain)
    u2 = GridField(values=grid_values, domain=domain)

    # Operation asserts
    assert jnp.all((u1 * u2).on_grid() == u1.on_grid() * u2.on_grid())
    assert jnp.all((u1 * 2.0).on_grid() == u1.on_grid() * 2.0)
    assert jnp.all((2.0 * u1).on_grid() == 2.0 * u1.on_grid())
    assert jnp.all((u1 * jnp.array([2.0])).on_grid() == u1.on_grid() * 2.0)
    assert jnp.all((jnp.array([2.0]) * u1).on_grid() == 2.0 * u1.on_grid())


def test_pow(domain, grid_values):
    """Test power operator for GridField."""
    u1 = GridField(values=grid_values, domain=domain)
    u2 = GridField(values=grid_values, domain=domain)

    # Operation asserts
    assert jnp.all((u1 ** u2).on_grid() == jnp.power(u1.on_grid(), u2.on_grid()))
    assert jnp.all((u1 ** 2.0).on_grid() == u1.on_grid() ** 2.0)
    assert jnp.all((u1 ** jnp.array([2.0])).on_grid() == u1.on_grid() ** 2.0)


def test_div(domain, grid_values):
    """Test division operator for GridField."""
    u1 = GridField(values=grid_values, domain=domain) + 2.0
    u2 = GridField(values=grid_values, domain=domain) + 1.0

    # Operation asserts
    assert jnp.all((u1 / 2.0).on_grid() == u1.on_grid() / 2.0)
    assert jnp.all((u1 / 2).on_grid() == u1.on_grid() / 2)
    assert jnp.allclose(
        (u1 / u2).on_grid(),
        jnp.divide(u1.on_grid(), u2.on_grid())
    )


def test_neg(domain, grid_values):
    """Test negation operator for GridField."""
    u = GridField(values=grid_values, domain=domain)

    # Operation asserts
    assert jnp.all((-u).on_grid() == -(u.on_grid()))


def test_compose(domain, grid_values):
    """Test composition operator."""
    def simple_func(x):
        return x + 1.0

    def complex_func(x):
        return jnp.sin(x) * jnp.exp(x)

    u = GridField(values=grid_values, domain=domain)

    # Opeartion asserts
    assert jnp.allclose(
        compose(u, simple_func).on_grid(), simple_func(grid_values))
    assert jnp.allclose(
        compose(u, complex_func).on_grid(), complex_func(grid_values))


def test_sum_over_dims(domain, grid_values):
    """Test summing over the last dimension."""
    u = GridField(values=grid_values, domain=domain)

    # Opeartion asserts
    assert jnp.allclose(
        sum_over_dims(u).on_grid(),
        jnp.sum(u.on_grid(), axis=-1, keepdims=True)
    )
