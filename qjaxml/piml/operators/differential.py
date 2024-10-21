"""
Module providing differential operators fo piml module.
"""
from typing import Optional

import jax
import jax.numpy as jnp

from qjaxml.piml.core import operator
from qjaxml.piml.fields import Continuous


@operator
def derivative(u: Continuous, axis: Optional[int] = 0) -> Continuous:
    """
    Compute the derivative of a continuous field along a specified axis.

    Parameters
    ----------
    u : Continuous
        The continuous field to differentiate.
    axis : Optional[int]
        The axis along which to take the derivative, default is 0.

    Returns
    -------
    Continuous
        A new continuous field representing the derivative along
        the specified axis.
    """
    if not isinstance(axis, int):
        raise ValueError("Argument `axis` must be int.")

    def grad_func(*args):
        f_jac = jax.jacfwd(fun=u, argnums=(0,))

        if len(args) == 1:
            return jnp.expand_dims(f_jac(args)[0][0][axis], -1)
        return jnp.expand_dims(f_jac(args[2])[0][0][axis], -1)

    return u.update_field_and_params(
        field_func=grad_func,
        params=u.params,
        batch_stats=u.batch_stats
    )


@operator
def gradient(u: Continuous) -> Continuous:
    """
    Compute the gradient of a continuous field.

    Parameters
    ----------
    u : Continuous
        The continuous field to differentiate.

    Returns
    -------
    Continuous
        A new continuous field representing the gradient.
    """
    def grad_func(*args):
        f_jac = jax.jacfwd(fun=u, argnums=(0,))

        if len(args) == 1:
            return f_jac(args)[0][0]
        return f_jac(args[2])[0][0]

    return u.update_field_and_params(
        field_func=grad_func,
        params=u.params,
        batch_stats=u.batch_stats
    )


@operator
def diag_jacobian(u: Continuous) -> Continuous:
    """
    Compute the diagonal of the Jacobian of a continuous field.

    Parameters
    ----------
    u : Continuous
        The continuous field for which to compute the diagonal Jacobian.

    Returns
    -------
    Continuous
        A new continuous field representing the diagonal of the Jacobian.
    """
    def diag_func(*args):
        f_jac = jax.jacfwd(fun=u, argnums=(0,))

        if len(args) == 1:
            return jnp.diag(f_jac(args)[0])
        return jnp.diag(f_jac(args[2])[0])

    return u.update_field_and_params(
        field_func=diag_func,
        params=u.params,
        batch_stats=u.batch_stats
    )


@operator
def laplacian(u: Continuous) -> Continuous:
    """
    Compute the Laplacian of a continuous field.

    Parameters
    ----------
    u : Continuous
        The continuous field for which to compute the Laplacian.

    Returns
    -------
    Continuous
        A new continuous field representing the Laplacian.
    """
    def grad_func(*args):
        hessian = jax.hessian(fun=u, argnums=(0,))

        if len(args) == 1:
            return jnp.diag(hessian(args)[0][0][0])
        return jnp.diag(hessian(args[2])[0][0][0])

    return u.update_field_and_params(
        field_func=grad_func,
        params=u.params,
        batch_stats=u.batch_stats
    )
