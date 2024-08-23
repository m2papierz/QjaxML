import jax.numpy as jnp

from qiml.piml._core import dispatch
from qiml.piml.fields.continuous import Continuous


@dispatch
def compose(x: Continuous, y: object) -> Continuous:
    """
    Composes a new field by applying the field `x` as an argument
    to field function.

    Parameters
    ----------
    x : Continuous
        A `Continuous` field representing a field function that will be
        composed with another function.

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
        domain=x.domain
    )


@dispatch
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
        domain=x.domain
    )


@dispatch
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
