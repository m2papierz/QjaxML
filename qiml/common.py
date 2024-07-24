"""
Module providing fuctionalities used across mulitple modules.
"""

from typing import Optional

import jmp
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from qiml.training.loss_scale import DynamicLossScale


DEFAULT_AMP_POLICY = jmp.Policy(
    compute_dtype=jnp.float32,
    param_dtype=jnp.float32,
    output_dtype=jnp.float32
)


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


@register_pytree_node_class
class ModelType:
    """
    Class for different types of models.

    Attributes:
    ----------
    CLASSICAL : int
        Represents a classical model type.
    QUANTUM : int
        Represents a quantum model type.
    """
    CLASSICAL: int = 0
    QUANTUM: int = 1
    HYBRID: int = 2

    def tree_flatten(self):
        """
        Flatten the ModelType object into its constituent
        data and metadata.
        """
        return [], {
            'CLASSICAL': self.CLASSICAL,
            'QUANTUM': self.QUANTUM
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """
        Reconstructs the ModelType object into its constituent
        data and metadata.
        """
        return cls(*children, **aux_data)
