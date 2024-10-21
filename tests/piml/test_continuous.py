"""
Pytests for Continuous field class.
"""
import pytest
import optax
import jax.numpy as jnp

from qjaxml.core.modules import HybridModule
from qjaxml.core.modules import ClassicalModule
from qjaxml.core.modules import QuantumModule
from qjaxml.core.modules import ModuleType

from qjaxml.core.state import HybridModuleState
from qjaxml.core.state import ClassicalModuleState
from qjaxml.core.state import QuantumModuleState
from qjaxml.core.parameters import ModuleParams
from qjaxml.core.parameters import BatchStats

from qjaxml.qml.circ.ansatz import TwoLocal
from qjaxml.qml.circ.data_encoding import AngleEmbedding
from qjaxml.models.classical.mlp import FullyConnected

from qjaxml.piml.domain import Domain
from qjaxml.piml.fields import Continuous
from qjaxml.piml.fields import FunctionType

from qjaxml.piml.operators.functional import compose
from qjaxml.piml.operators.functional import shift_operator
from qjaxml.piml.operators.functional import sum_over_dims
from qjaxml.piml.operators.differential import derivative

# pylint: disable=W0621
# pylint: disable=C3001
# pylint: disable=E1130
# flake8: noqa


@pytest.fixture
def domain():
    """Test domain instance."""
    return Domain()


@pytest.fixture
def c_state():
    """Test classical module state."""
    return ClassicalModuleState.create(
        module=ClassicalModule(
            input_shape=(10, 2),
            flax_module=FullyConnected(
                2, 1, 16, 5,
                batch_norm=False,
                activation_fn='tanh'
            )
        ),
        optimizer=optax.adam(1e-4)
    )


def test_from_function(domain):
    """Test Continuous instantiation from function."""
    u = Continuous.from_function(
        field_func=lambda x: x * 2.0, domain=domain)

    assert u.params is None
    assert u.batch_stats is None
    assert u.domain == domain
    assert u.func_type == FunctionType.FUNCTION
    assert all(u.on_grid()[0, 0] == domain.grid[0, 0] * 2.0)


def test_c_module(domain, c_state):
    """
    Test Continuous instantiation and functionalities from
    the classical module.
    """
    u = Continuous.from_module(
        module_state=c_state, domain=domain)

    assert u.params == c_state.params
    assert u.batch_stats == c_state.batch_stats
    assert u.domain == domain
    assert u.func_type == ModuleType.CLASSICAL
    assert u.on_grid().shape == domain.grid[:, :, :1].shape


def test_h_module(domain):
    """
    Test Continuous instantiation and functionalities from
    the hybrid module.
    """
    mlp = FullyConnected(
        2, 2, 16, 5, batch_norm=False, activation_fn='tanh')
    c_m = ClassicalModule(
        input_shape=(10, 2), flax_module=mlp)
    q_m = QuantumModule(
        2, ansatz=TwoLocal(2), feature_map=AngleEmbedding(2))
    h_m = HybridModule(components=[c_m, q_m])
    h_state = HybridModuleState.create(
        module=h_m, optimizer=optax.adam(1e-3))

    u = Continuous.from_module(
        module_state=h_state, domain=domain)

    assert u.params == h_state.params
    assert u.batch_stats == h_state.batch_stats
    assert u.domain == domain
    assert u.func_type == ModuleType.HYBRID
    assert u.on_grid().shape == domain.grid[:, :, :1].shape


def test_update_field_and_params(domain, c_state):
    """Test updating the field function and parameters."""
    u = Continuous.from_module(
        module_state=c_state, domain=domain)

    new_func = lambda x: x + 1
    new_params = ModuleParams()
    new_batch_stats = BatchStats()
    u_updated = u.update_field_and_params(
        field_func=new_func,
        params=new_params,
        batch_stats=new_batch_stats
    )

    assert u_updated.field_func == new_func
    assert u_updated.params == new_params
    assert u_updated.batch_stats == new_batch_stats


def test_invalid_function_signature(domain):
    """Test instantiation from function with invalid signature."""
    def invalid_function(*args):
        return args[0] ** 2

    with pytest.raises(ValueError):
        Continuous.from_function(
            field_func=invalid_function, domain=domain)


def test_invalid_module_type():
    """Test Continuous instantiate with invalid module type."""
    with pytest.raises(AttributeError):
        Continuous.from_module(
            module_state=QuantumModuleState.create(
                module=QuantumModule(2, TwoLocal(2), AngleEmbedding(2)),
                optimizer=optax.adam(1e-4)
            ),
            domain=Domain()
        )


def test_add(domain, c_state):
    """Test addition operator."""
    u1 = Continuous.from_module(
        module_state=c_state, domain=domain)
    u2 = Continuous.from_module(
        module_state=c_state, domain=domain)

    # Opeartion asserts
    assert jnp.all((u1 + u2).on_grid() == u1.on_grid() + u2.on_grid())
    assert jnp.all((u1 + 2.0).on_grid() == u1.on_grid() + 2.0)
    assert jnp.all((2.0 + u1).on_grid() == u1.on_grid() + 2.0)
    assert jnp.all((u1 + jnp.array([2.0])).on_grid() == u1.on_grid() + 2.0)
    assert jnp.all((jnp.array([2.0]) + u1).on_grid() == u1.on_grid() + 2.0)
    with pytest.raises(NotImplementedError):
        (u1 + 2)(domain.origin)


def test_sub(domain, c_state):
    """Test substraction operator."""
    u1 = Continuous.from_module(
        module_state=c_state, domain=domain)
    u2 = Continuous.from_module(
        module_state=c_state, domain=domain)

    # Opeartion asserts
    assert jnp.all((u1 - u2).on_grid() == u1.on_grid() - u2.on_grid())
    assert jnp.all((u1 - 2.0).on_grid() == u1.on_grid() - 2.0)
    assert jnp.all((2.0 - u1).on_grid() == u1.on_grid() - 2.0)
    assert jnp.all((u1 - jnp.array([2.0])).on_grid() == u1.on_grid() - 2.0)
    assert jnp.all((jnp.array([2.0]) - u1).on_grid() == u1.on_grid() - 2.0)
    with pytest.raises(NotImplementedError):
        (u1 - 2)(domain.origin)


def test_mul(domain, c_state):
    """Test multiplication operator."""
    u1 = Continuous.from_module(
        module_state=c_state, domain=domain)
    u2 = Continuous.from_module(
        module_state=c_state, domain=domain)

    # Opeartion asserts
    assert jnp.all((u1 * u2).on_grid() == u1.on_grid() * u2.on_grid())
    assert jnp.all((u1 * 2.0).on_grid() == u1.on_grid() * 2.0)
    assert jnp.all((2.0 * u1).on_grid() == u1.on_grid() * 2.0)
    assert jnp.all((u1 * 2).on_grid() == u1.on_grid() * 2)
    assert jnp.all((2 * u1).on_grid() == u1.on_grid() * 2)
    assert jnp.all((u1 * jnp.array([2.0])).on_grid() == u1.on_grid() * 2.0)
    assert jnp.all((jnp.array([2.0]) * u1).on_grid() == u1.on_grid() * 2.0)


def test_pow(domain, c_state):
    """Test power operator."""
    u1 = Continuous.from_module(
        module_state=c_state, domain=domain)
    u2 = Continuous.from_module(
        module_state=c_state, domain=domain)

    # The filed has negative values, so there will appear nans
    pow_result = jnp.nan_to_num(
        (u1 ** u2).on_grid(), nan=0.0)
    pow_expected = jnp.nan_to_num(
        jnp.power(u1.on_grid(), u2.on_grid()), nan=0.0)

    # Opeartion asserts
    assert jnp.all(pow_result == pow_expected)
    assert jnp.all((u1 ** jnp.array([2.0])).on_grid() ==  u1.on_grid() ** 2.0)
    assert jnp.all((u1 ** 2.0).on_grid() ==  u1.on_grid() ** 2.0)
    assert jnp.all((u1 ** 2).on_grid() == u1.on_grid() ** 2)
    with pytest.raises(TypeError):
        (2.0 ** u1)(domain.origin)


def test_div(domain, c_state):
    """Test division operator."""
    u1 = Continuous.from_module(
        module_state=c_state, domain=domain) + 2.0
    u2 = Continuous.from_module(
        module_state=c_state, domain=domain) + 1.0

    # Check params and batch_stats
    assert len((u1 / u2).params) == 2
    assert (u1 / u2).params[0] == u1.params
    assert (u1 / u2).params[1] == u2.params
    assert len((u1 / u2).batch_stats) == 2
    assert (u1 / u2).batch_stats[0] == u1.batch_stats
    assert (u1 / u2).batch_stats[1] == u2.batch_stats

    # Opeartion asserts
    assert jnp.allclose((u1 / u2).on_grid(), jnp.divide(u1.on_grid(), u2.on_grid()))
    assert jnp.all((u1 / 2.0).on_grid() ==  u1.on_grid() / 2.0)
    assert jnp.all((u1 / 2).on_grid() == u1.on_grid() / 2)
    assert jnp.all((u1 / jnp.array([2.0])).on_grid() == u1.on_grid() / 2.0)
    with pytest.raises(TypeError):
        (2.0 / u1)(domain.origin)


def test_neg(domain, c_state):
    """Test negation operator."""
    u = Continuous.from_module(
        module_state=c_state, domain=domain)

    # Opeartion asserts
    assert jnp.all((-u).on_grid() == -(u.on_grid()))


def test_compose(domain, c_state):
    """Test composition operator."""
    def simple_func(x):
        return x + 1.0

    def complex_func(x):
        return jnp.sin(x) * jnp.exp(x)

    u = Continuous.from_module(
        module_state=c_state, domain=domain) + 2.0
    x = domain.origin

    # Check params and batch_stats
    assert compose(u, simple_func).params == u.params
    assert compose(u, simple_func).batch_stats == u.batch_stats
    assert compose(u, simple_func).domain == u.domain

    # Opeartion asserts
    assert jnp.allclose(compose(u, simple_func)(x), simple_func(u(x)))
    assert jnp.allclose(compose(u, complex_func)(x), complex_func(u(x)))


def test_shift_operator(domain, c_state):
    """Test the shift field operator."""
    u = Continuous.from_module(
        module_state=c_state, domain=domain) + 2.0
    x = domain.origin
    dx1 = jnp.array([1.0])
    dx2 = jnp.array([-2.0])
    dx3 = jnp.array([1.0, 2.0])

    # Check params and batch_stats
    assert shift_operator(u, dx1).params == u.params
    assert shift_operator(u, dx1).batch_stats == u.batch_stats
    assert shift_operator(u, dx1).domain == u.domain

    # Opeartion asserts
    assert jnp.allclose(shift_operator(u, dx1)(x), u(x + dx1))
    assert jnp.allclose(shift_operator(u, dx2)(x), u(x + dx2))
    assert jnp.allclose(shift_operator(u, dx3)(x), u(x + dx3))


def test_sum_over_dims(domain, c_state):
    """Test summing over the last dimension."""
    u = Continuous.from_module(
        module_state=c_state, domain=domain) + 2.0

    # Opeartion asserts
    assert jnp.allclose(
        sum_over_dims(u).on_grid(),
        jnp.sum(u.on_grid(), axis=-1, keepdims=True)
    )


def test_derivative(domain):
    """Test derivative operator."""
    def f(x):
        return jnp.sin(x[0])

    def f_exp_x(x):
        return jnp.expand_dims(jnp.cos(x[0]), -1)

    def f_exp_y(x):
        return jnp.expand_dims(0.0, -1)

    # Create a field and the exprected fields
    u = Continuous.from_function(
        field_func=f, domain=domain)
    exp_dx = Continuous.from_function(
        field_func=f_exp_x, domain=domain)
    exp_dy = Continuous.from_function(
        field_func=f_exp_y, domain=domain)

    # Compute the derivative fields
    dx = derivative(u, axis=0).on_grid()[:, :, 0]
    dy = derivative(u, axis=1).on_grid()[:, :, 0]

    # Opeartion asserts
    assert jnp.allclose(dx, exp_dx.on_grid())
    assert jnp.allclose(dy, exp_dy.on_grid())
