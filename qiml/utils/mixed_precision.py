"""
Module providiing the loss scalers for mixed-precision training.
"""
import dataclasses
import functools
import warnings

from typing import Tuple
from typing import Union
from typing import TypeVar
from typing import Dict
from typing import Any
from typing import Optional

import jax
import jmp
import jax.numpy as jnp
from jax import tree_util
from flax import struct

T = TypeVar("T")


DEFAULT_AMP_POLICY = jmp.Policy(
    compute_dtype=jnp.float32,
    param_dtype=jnp.float32,
    output_dtype=jnp.float32
)


def register_empty_pytree(cls):
    """
    Register a class as a PyTree node with no children.

    This function registers the given class `cls` with JAX's PyTree utilities,
    specifying that instances of this class have no children nodes.

    Parameters
    ----------
    cls : type
        The class to be registered as a PyTree node.
    """
    tree_util.register_pytree_node(
        cls, lambda x: ((), x), lambda x, _: x)


def all_finite(tree) -> jnp.ndarray:
    """Returns a scalar ndarray indicating if the input arrays are finite."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.array(True)
    else:
        leaves = map(jnp.isfinite, leaves)
        leaves = map(jnp.all, leaves)
        return jnp.stack(list(leaves)).all()


def select_tree(
    pred: jnp.ndarray,
    a: T,
    b: T
) -> T:
    """Selects a pytree based on the given predicate."""
    assert pred.ndim == 0 and pred.dtype == jnp.bool_, (
        "expected boolean scalar")
    return jax.tree_util.tree_map(
        functools.partial(jax.lax.select, pred), a, b)


def warn_if_not_floating(
    x: Union[jnp.ndarray, object],
    var_name: str
) -> None:
    """
    Produces a warning if the given array does not have a floating type.

    This function handles an edgecase where Jax passes in an `object()` to
    determine the structure of user defined pytrees during compilation. They
    recommend explicitly checking if the array in question has the
    type `object`.

    From the Jax documentation: "The __init__ and __new__ methods of custom
    PyTree classes should generally avoid doing any array conversion or other
    input validation, or else anticipate and handle these special cases."

    See:
    https://jax.readthedocs.io/en/latest/pytrees.html#custom-pytrees-and-initialization

    Parameters:
    -----------
    x : Union[jnp.ndarray, object]
        Any object.
    var_name : str
        A useful name to put in error messages.
    """
    if type(x) is object:  # pylint: disable=unidiomatic-typecheck
        return
    x_dtype = jax.eval_shape(lambda: x).dtype
    if not jnp.issubdtype(x_dtype, jnp.floating):
        warnings.warn(f"Expected floating type for {var_name}, got {x_dtype}")


@struct.dataclass
class StaticLossScale:
    """Scales and unscales by a fixed constant."""

    loss_scale: jnp.ndarray

    def scale(self, tree: T) -> T:
        """
        Scale the values in the input tree by the loss scale factor.

        Parameters
        ----------
        tree : T
            Input tree structure containing arrays to be scaled.

        Returns
        -------
        T
            Tree structure with scaled values.
        """
        return jax.tree_util.tree_map(
            lambda x: x * self.loss_scale, tree)

    def unscale(self, tree: T) -> T:
        """
        Unscale the values in the input tree by the inverse of the
        loss scale factor.

        Parameters
        ----------
        tree : T
            Input tree structure containing arrays to be unscaled.

        Returns
        -------
        T
            Tree structure with unscaled values.
        """
        inv_loss_scale = 1 / self.loss_scale
        return jax.tree_util.tree_map(
            lambda x: x * inv_loss_scale, tree)


@struct.dataclass
class DynamicLossScale:
    """
    Dynamic loss scale.

    Dynamic loss scaling tries to determine the largest loss scale value that
    will keep gradients finite. It does this by increasing the loss scale every
    `period` steps by `factor` if the grads remain finite, otherwise it reduces
    the loss scale by `1 / factor` and resets the counter.
    """
    loss_scale: jnp.ndarray
    counter: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.zeros([], jnp.int32))
    period: int = 2000
    factor: int = 2
    min_loss_scale: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.ones([], jnp.float16))

    def __post_init__(self) -> None:
        warn_if_not_floating(self.loss_scale, "loss_scale")
        warn_if_not_floating(self.min_loss_scale, "min_loss_scale")

    def scale(self, tree: T) -> T:
        """
        Scale the values in the input tree by the loss scale factor.

        Parameters
        ----------
        tree : T
            Input tree structure containing arrays to be scaled.

        Returns
        -------
        T
            Tree structure with scaled values.
        """
        return jax.tree_util.tree_map(
            lambda x: (x * self.loss_scale).astype(x.dtype), tree)

    def unscale(self, tree: T) -> T:
        """
        Unscale the values in the input tree by the inverse of the loss
        scale factor.

        Parameters
        ----------
        tree : T
            Input tree structure containing arrays to be unscaled.

        Returns
        -------
        T
            Tree structure with unscaled values.
        """
        inv_loss_scale = 1 / self.loss_scale
        return jax.tree_util.tree_map(
            lambda x: (x * inv_loss_scale).astype(x.dtype), tree)

    def tree_flatten(self) -> Tuple[list, Dict[str, Any]]:
        """
        Flatten the DynamicLossScale object into its constituent data
        and metadata.
        """
        return [], {
            'loss_scale': self.loss_scale,
            'counter': self.counter,
            'period': self.period,
            'factor': self.factor,
            'min_loss_scale': self.min_loss_scale
        }

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: Dict[str, Any],
        children: list
    ) -> "DynamicLossScale":
        """
        Reconstruct a DynamicLossScale object from its constituent data
        and metadata.
        """
        return cls(*children, **aux_data)

    def adjust(
        self,
        grads_finite: jnp.ndarray
    ) -> "DynamicLossScale":
        """
        Adjust the loss scale based on whether gradients are finite.

        Parameters
        ----------
        grads_finite : jnp.ndarray
            A boolean scalar indicating the finiteness of the gradients.

        Returns
        -------
        DynamicLossScale
            The adjusted DynamicLossScale object.
        """
        assert grads_finite.ndim == 0, "Expected boolean scalar"

        def first_finite(a, b):
            return jax.lax.select(jnp.isfinite(a).all(), a, b)

        loss_scale = jax.lax.select(
            grads_finite,

            # When grads are finite increase loss scale periodically.
            jax.lax.select(
                self.counter == (self.period - 1),
                first_finite(
                    self.loss_scale * self.factor, self.loss_scale
                ), self.loss_scale
            ),

            # If grads are non finite reduce loss scale.
            jnp.maximum(
                self.min_loss_scale, self.loss_scale / self.factor))

        counter = ((self.counter + 1) % self.period) * grads_finite

        return DynamicLossScale(
            loss_scale=loss_scale,
            counter=counter,
            period=self.period,
            factor=self.factor,
            min_loss_scale=self.min_loss_scale
        )


LossScale = Union[StaticLossScale, DynamicLossScale]


def set_amp_policy(
    amp_policy: Optional[jmp.Policy]
) -> tuple[jmp.Policy, Optional[DynamicLossScale]]:
    """
    Set the automatic mixed precision (AMP) policy and initialize
    loss scaling if needed.

    Parameters
    ----------
    amp_policy : jmp.Policy, optional
        The AMP policy to set. If None, the default AMP policy
        will be used.

    Returns
    -------
    amp_policy : jmp.Policy
        The AMP policy to use.
    loss_scale : DynamicLossScale, optional
        The loss scale object if the compute dtype is
        half precision, otherwise None.
    """
    if amp_policy is None:
        amp_policy = DEFAULT_AMP_POLICY

    if amp_policy.compute_dtype == jmp.half_dtype():
        loss_scale = DynamicLossScale(jmp.half_dtype()(2 ** 15))
    else:
        loss_scale = None

    return amp_policy, loss_scale
