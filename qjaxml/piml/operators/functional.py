"""
Module providing functional operators fo piml module.
"""
import jax.numpy as jnp

from qjaxml.piml.core import operator
from qjaxml.piml.fields import Continuous
from qjaxml.piml.fields import GridField

# pylint: disable=E0102
# flake8: noqa


@operator
def compose(x: Continuous, y: object) -> Continuous:
    """
    Composes a new field by applying the field `x` as an argument
    to field function.

    Parameters
    ----------
    x : Continuous
        A `Continuous` field representing a field function that will be
        composed with another function.
    y : object
        Function that will be used for the composition.

    Returns
    -------
    Continuous
        A new `Continuous` field with the composed function.
    """
    def composed_func(*args):
        return y(x(args[2]))

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=composed_func,
        domain=x.domain,
        func_type=x.func_type
    )


@operator
def compose(x: GridField, y: object) -> GridField:
    """
    Maps the given function over the values the `GridField`.

    Parameters
    ----------
    x : GridField
        A `GridField` field representing a field function that will be
        composed with another function.
    y : object
        Function that will be used for the composition.

    Returns
    -------
    GridField
        A new `GridField` field with the composed function.
    """
    return x.update_values(y(x.values))


@operator
def shift_operator(x: Continuous, dx: object) -> Continuous:
    """
    Shifts the input field `x` by a specified amount `dx`.

    Parameters
    ----------
    x : Continuous
        A `Continuous` object representing the field to be shifted.
    dx : object
        The shift amount to apply to the field along the specified dimension.

    Returns
    -------
    Continuous
        A new `Continuous` object representing the shifted field.
    """
    def shifted_field(*args):
        return x(args[2] + jnp.array(dx))

    return Continuous(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=shifted_field,
        domain=x.domain,
        func_type=x.func_type
    )


@operator
def sum_over_dims(x: Continuous) -> Continuous:
    """
    Sums the input field `x` over its last dimension.

    Parameters
    ----------
    x : Continuous
        A `Continuous` object representing the field to be summed over.

    Returns
    -------
    Continuous
        A new `Continuous` object with the field function that sums over
        the last dimension.
    """
    def sum_func(*args):
        return jnp.sum(x(args[2]), axis=-1, keepdims=True)

    return x.update_field_and_params(
        params=x.params,
        batch_stats=x.batch_stats,
        field_func=sum_func
    )

@operator
def sum_over_dims(x: GridField) -> GridField:
    """
    Sums the input field `x` over its last dimension.

    Parameters
    ----------
    x : GridField
        A `GridField` object representing the field to be summed over.

    Returns
    -------
    GridField
        A new `GridField` object with the field function that sums over
        the last dimension.
    """
    return x.update_values(
        values=jnp.sum(x.values, axis=-1, keepdims=True)
    )
