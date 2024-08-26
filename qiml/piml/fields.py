import inspect
from typing import Callable

import jax
import jax.numpy as jnp
from flax import struct

from qiml.core.modules import ModuleType
from qiml.core.state import ModuleState
from qiml.core.state import QuantumModuleState
from qiml.core.parameters import ModuleParams
from qiml.core.parameters import BatchStats

from qiml.piml.domain import Domain
from qiml.piml._core import Field

# pylint: disable=E1102
# pylint: disable=E1101
# pylint: disable=W0223


@struct.dataclass
class FunctionType:
    """Module types map."""
    FUNCTION: int = struct.field(default=-1, pytree_node=False)
    C_MODULE: int = struct.field(
        default=ModuleType.CLASSICAL, pytree_node=False)
    H_MODULE: int = struct.field(
        default=ModuleType.HYBRID, pytree_node=False)


@struct.dataclass
class Continuous(Field):
    """
    A class representing a continuous discretization of the field that can be
    constructed from a function or a module. This discretization assumes that
    the field is a function of the provided parameters and a point in the
    domain. It can handle various types of fields, such as those defined by a
    function or derived from a qiml Module (classical or hybrid).

    Attributes
    ----------
    params : ModuleParams
        Parameters associated with the module.
    batch_stats : BatchStats
        Batch statistics associated with the module, if any.
    field_func : Callable
        The function or module defining the field.
    domain : Domain
        The domain over which the field is defined.
    """
    params: ModuleParams = struct.field(pytree_node=True)
    batch_stats: BatchStats = struct.field(pytree_node=True)

    field_func: Callable = struct.field(pytree_node=False)
    domain: Domain = struct.field(pytree_node=False)
    func_type: int = struct.field(pytree_node=False)

    @property
    def is_complex(self) -> bool:
        """Return whether the field is complex."""
        return jnp.iscomplexobj(self(self.domain.origin))

    @property
    def dims(self):
        """Return the dimension of the field."""
        return jax.eval_shape(self, self.domain.origin).shape

    @classmethod
    def from_function(
        cls,
        field_func: Callable,
        domain: Domain
    ) -> "Continuous":
        """
        Creates a `Continuous` instance from a function.

        Parameters
        ----------
        field_func : Callable
            The function defining the field.
        domain : Domain
            The domain over which the field is defined.

        Returns
        -------
        Continuous
            A new `Continuous` instance with the specified function and domain.
        """
        # Ensure the function accepts exactly one argument named 'x'
        func_params = inspect.signature(field_func).parameters
        if len(func_params) != 1 or next(iter(func_params)) != 'x':
            raise ValueError("The function's argument must be named 'x'.")

        return cls(
            params=None,
            batch_stats=None,
            field_func=field_func,
            domain=domain,
            func_type=FunctionType.FUNCTION

        )

    @classmethod
    def from_module(
        cls,
        module_state: ModuleState,
        domain: Domain
    ) -> "Continuous":
        """
        Creates a `Continuous` instance from a module state.

        Parameters
        ----------
        module_state : ModuleState
            The state of the module, either classical or hybrid.
        domain : Domain
            The domain over which the field is defined.

        Returns
        -------
        Continuous
            A new `Continuous` instance with the module's parameters, batch
            statistics, and associated function.
        """
        if isinstance(module_state, QuantumModuleState):
            raise AttributeError(
                "Continuous field can only operate with classical or "
                "hybrid modules."
            )

        return cls(
            params=module_state.params,
            batch_stats=module_state.batch_stats,
            field_func=module_state.module,
            domain=domain,
            func_type=module_state.module_type
        )

    def on_grid(self) -> jax.Array:
        """
        Applies the field function over the domain grid. This method
        maps the field function across the grid points of the domain.

        Returns
        -------
        jax.Array
            The result of applying the function over the grid.
        """
        func = self.__call__
        for _ in range(self.domain.ndim):
            func = jax.vmap(func, in_axes=0)
        return func(self.domain.grid)

    def update_field_and_params(
        self,
        field_func: Callable,
        params: ModuleParams,
        batch_stats: BatchStats
    ) -> "Continuous":
        """
        Updates the field parameters and batch statistics.

        Parameters
        ----------
        field_func : Callable
            The new field function.
        params : ModuleParams
            The new parameters for the field.
        batch_stats : BatchStats
            The new batch statistics for the field.

        Returns
        -------
        Continuous
            A new `Continuous` instance with the updated field function,
            parameters, and batch statistics.
        """
        return self.replace(
            field_func=field_func,
            params=params,
            batch_stats=batch_stats
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Evaluates the field on the input `x`.

        Parameters
        ----------
        x : jax.Array
            The input array on which the field is evaluated.

        Returns
        -------
        jax.Array
            The result of the field evaluation.
        """
        if self.func_type == FunctionType.C_MODULE:
            field = self.field_func(
                self.params, self.batch_stats, x, False)
        elif self.func_type == FunctionType.H_MODULE:
            field = self.field_func(
                self.params, self.batch_stats, x, False, False)
        else:
            field = self.field_func(x)

        if isinstance(field, tuple):
            return field[0]
        return field
