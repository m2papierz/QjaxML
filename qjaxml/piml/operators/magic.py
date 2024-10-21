"""
Module providing magic operators fo piml module.
"""
from typing import Callable
from typing import Union

import jax
import jax.numpy as jnp

from qjaxml.piml.core import operator
from qjaxml.piml.fields import Continuous
from qjaxml.piml.fields import GridField

# pylint: disable=E0102
# flake8: noqa


def _combine_functions(
    func_x: Callable,
    func_y: Callable,
    op: Callable
) -> Callable:
    """
    Combine two field functions using a specified binary operation. This
    helper function creates a new function that applies a binary operation
    (e.g., addition, subtraction) to the outputs of two field functions.
    The resulting function can then be used to combine the fields in a
    specified way.

    Parameters
    ----------
    func_x : Callable
        The first field function to combine.
    func_y : Callable
        The second field function to combine.
    op : Callable
        A binary operation that combines the outputs of `func_x` and `func_y`.
        The operation should take two arguments and return a single value.

    Returns
    -------
    Callable
        A new function that, when called, applies the binary operation `op` to
        the results of `func_x` and `func_y` using the corresponding inputs.
    """
    def field_func(*args):
        result_x = func_x(args[0][0], args[1][0], *args[2:])
        result_y = func_y(args[0][1], args[1][1], *args[2:])

        if isinstance(result_x, tuple):
            result_x = result_x[0]

        if isinstance(result_y, tuple):
            result_y = result_y[0]

        return op(result_x, result_y)
    return field_func


@operator.register('__add__', Continuous)
def __add__(x: Continuous, y: Continuous) -> Continuous:
    field_func = _combine_functions(
        x.field_func, y.field_func, jnp.add)

    return Continuous(
        params=[x.params, y.params],
        batch_stats=[x.batch_stats, y.batch_stats],
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__add__', Continuous)
def __add__(x: Continuous, y: Union[jax.Array, float]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field + y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__radd__', Continuous)
def __radd__(x: Continuous, y: Union[jax.Array, float]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field + y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__add__', GridField)
def __add__(x: GridField, y: GridField) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x, y: x + y, x.values, y.values)
    )


@operator.register('__add__', GridField)
def __add__(x: GridField, y: Union[jax.Array, float]) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x: x + y, x.values)
    )


@operator.register('__radd__', GridField)
def __radd__(x: GridField, y: Union[jax.Array, float]) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x: x + y, x.values)
    )


@operator.register('__sub__', Continuous)
def __sub__(x: Continuous, y: Continuous) -> Continuous:
    field_func = _combine_functions(
        x.field_func, y.field_func, jnp.subtract)

    return Continuous(
        params=[x.params, y.params],
        batch_stats=[x.batch_stats, y.batch_stats],
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__sub__', Continuous)
def __sub__(x: Continuous, y: Union[jax.Array, float]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field - y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__rsub__', Continuous)
def __rsub__(x: Continuous, y: Union[jax.Array, float]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field - y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__sub__', GridField)
def __sub__(x: GridField, y: GridField) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x, y: x - y, x.values, y.values)
    )


@operator.register('__sub__', GridField)
def __sub__(x: GridField, y: Union[jax.Array, float]) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x: x - y, x.values)
    )


@operator.register('__rsub__', GridField)
def __rsub__(x: GridField, y: Union[jax.Array, float]) -> GridField:
    return (-x) + y


@operator.register('__mul__', Continuous)
def __mul__(x: Continuous, y: Continuous) -> Continuous:
    field_func = _combine_functions(
        x.field_func, y.field_func, jnp.multiply)

    return Continuous(
        params=[x.params, y.params],
        batch_stats=[x.batch_stats, y.batch_stats],
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__mul__', Continuous)
def __mul__(x: Continuous, y: Union[jax.Array, float, int]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field * y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__rmul__', Continuous)
def __rmul__(x: Continuous, y: Union[jax.Array, float, int]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field * y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__mul__', GridField)
def __mul__(x: GridField, y: GridField):
    return x.update_values(
        values=jax.tree.map(lambda x, y: x * y, x.values, y.values)
    )


@operator.register('__mul__', GridField)
def __mul__(x: GridField, y: Union[jax.Array, float, int]):
    return x.update_values(
        values=jax.tree.map(lambda x: x * y, x.values)
    )


@operator.register('__rmul__', GridField)
def __rmul__(x: GridField, y: Union[jax.Array, float, int]):
    return x.update_values(
        values=jax.tree.map(lambda x: x * y, x.values)
    )


@operator.register('__pow__', Continuous)
def __pow__(x: Continuous, y: Continuous) -> Continuous:
    field_func = _combine_functions(
        x.field_func, y.field_func, jnp.power)

    return Continuous(
        params=[x.params, y.params],
        batch_stats=[x.batch_stats, y.batch_stats],
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__pow__', Continuous)
def __pow__(x: Continuous, y: Union[jax.Array, float, int]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field ** y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__pow__', GridField)
def __pow__(x: GridField, y: GridField) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x, y: x ** y, x.values, y.values)
    )


@operator.register('__pow__', GridField)
def __pow__(x: GridField, y: Union[jax.Array, float, int]) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x: x ** y, x.values)
    )


@operator.register('__truediv__', Continuous)
def __truediv__(x: Continuous, y: Continuous) -> Continuous:
    field_func = _combine_functions(
        x.field_func, y.field_func, jnp.divide)

    return Continuous(
        params=[x.params, y.params],
        batch_stats=[x.batch_stats, y.batch_stats],
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__truediv__', Continuous)
def __truediv__(x: Continuous, y: Union[jax.Array, float, int]) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return field / y

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__truediv__', GridField)
def __truediv__(x: GridField, y: GridField) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x, y: x / y, x.values, y.values)
    )


@operator.register('__truediv__', GridField)
def __truediv__(x: GridField, y: Union[jax.Array, float, int]) -> GridField:
    return x.update_values(
        values=jax.tree.map(lambda x: x / y, x.values)
    )


@operator.register('__neg__', Continuous)
def __neg__(x: Continuous) -> Continuous:
    def field_func(*args):
        field = x.field_func(args[0], args[1], *args[2:])

        if isinstance(field, tuple):
            field = field[0]

        return -field

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=field_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator.register('__neg__', GridField)
def __neg__(x: GridField):
    return x.update_values(
        values=jax.tree.map(lambda x: -x, x.values)
    )
