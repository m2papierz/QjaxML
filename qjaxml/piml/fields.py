import inspect
from typing import Callable
from typing import Optional

import jax
import jax.numpy as jnp
from flax import struct

from qjaxml.core.modules import ModuleType
from qjaxml.core.state import ModuleState
from qjaxml.core.state import QuantumModuleState
from qjaxml.core.parameters import ModuleParams
from qjaxml.core.parameters import BatchStats

from qjaxml.piml.domain import Domain
from qjaxml.piml.core import Field

# pylint: disable=E1102
# pylint: disable=E1101
# pylint: disable=E1136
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


@struct.dataclass
class GridField(Field):
    """
    A class representing a grid-based discretization of a field.

    This class is used to manage fields that are discretized on a grid within
    a specified domain. The field values are stored in a multi-dimensional
    array, and the class provides methods to manipulate and access these
    values, including support for batch or time dimensions.

    Attributes
    ----------
    values : jax.Array
        The array of field values defined on the grid points within the domain.
    domain : Domain
        The domain over which the field is defined.
    """
    values: jax.Array = struct.field(pytree_node=True)
    domain: Domain = struct.field(pytree_node=False)

    @property
    def is_complex(self) -> bool:
        """Return whether the field is complex."""
        return (
            self.values.dtype == jnp.complex64 or
            self.values.dtype == jnp.complex128
        )

    @property
    def dims(self):
        """Return the dimension of the field."""
        return self.values.shape[-1]

    @classmethod
    def from_grid(
        cls,
        values: jax.Array,
        domain: Domain
    ) -> "GridField":
        """
        Creates an OnGrid field from a grid of values.

        Parameters
        ----------
        values : jax.Array
            The grid of filed values.
        domain : Domain
            The domain over which the field is defined.

        Returns
        -------
        GridField
            A new `GridField` instance.
        """
        return cls(values=values, domain=domain)

    @classmethod
    def empty(
        cls,
        domain: Domain,
        dims: Optional[int] = 1
    ) -> "GridField":
        """
        Create an empty `GridField` with zero values. This method generates a
        `GridField` object where all grid values are initialized to zero. The
        shape of the grid is determined by the domain and the specified number
        of dimensions.

        Parameters
        ----------
        domain : Domain
            The domain over which the field is defined.
        dims : int, optional
            The number of dimensions (e.g., fields or channels) to add to the
            grid, default is 1.

        Returns
        -------
        GridField
            A `GridField` instance with all grid values set to zero.
        """
        return cls(
            values=jnp.zeros(tuple(list(domain.N) + [dims])),
            domain=domain
        )

    def on_grid(self):
        """The field on the grid points of the domain."""
        return self.values

    def update_values(
        self,
        values
    ) -> "GridField":
        """
        Replaces the parameters of the discretization with new ones.

        Parameters
        ----------
        values : jax.Array
            The new values of the field.

        Returns
        -------
        OnGrid
            A linear discretization with the new values.
        """
        return self.replace(values=values)

    def __getitem__(self, idx: int) -> "GridField":
        """
        Return a specific field from the grid by indexing along the
        leading dimensions.

        This method allows to index into the `GridField` object when
        there are leading batch or time dimensions present in the grid
        values. Indexing is only supported if the grid has at least one
        batch or time dimension.

        Parameters
        ----------
        idx : int or tuple of ints
            The index or indices used to select a specific field from the
            leading batch or time dimensions.

        Returns
        -------
        GridField
            A new `GridField` instance corresponding to the indexed field.

        Raises
        ------
        IndexError
            If the grid does not have any leading batch or time dimensions,
            and indexing is therefore not possible.

        Examples
        --------
        >>> domain = Domain((16, 16))
        >>> values = random.uniform(key, (10, 16, 16, 1))
        >>> grid_field = GridField(values, domain)
        >>> print(grid_field[5].values.shape)
        (16, 16, 1)
        """
        if self.domain.ndim + 1 == len(self.values.shape):
            raise IndexError(
                "Indexing is only supported if the grid has at least "
                "one batch or time dimension."
            )
        return self.replace(values=self.values[idx])
