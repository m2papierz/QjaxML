"""
Module providing dataclasses for modules parameters.
"""
from typing import Tuple
from typing import Union
from typing import Iterable

from flax import struct
import jax.numpy as jnp


def tuple_like(cls):
    """
    Decorator that adds tuple-like behavior to a class.

    Parameters
    ----------
    cls : class
        The class to be decorated.

    Returns
    -------
    class
        The decorated class with tuple methods.
    """
    def make_method(_method):
        def method(self, *args, **kwargs):
            return getattr(self.params, _method)(*args, **kwargs)
        return method

    # Overriding the __getitem__ method to handle indexing
    def __getitem__(self, index):
        return self.params[index]

    # Assigning the custom __getitem__ method to the class
    cls.__getitem__ = __getitem__

    # Adding relevant tuple methods
    for _method in [
        '__len__', '__iter__', 'count', 'index'
    ]:
        setattr(cls, _method, make_method(_method))

    return cls


@tuple_like
@struct.dataclass
class ModuleParams:
    """
    Dataclass storing parameters of the module
    as a tuple of JAX numpy arrays.

    Attributes
    ----------
    params : Tuple[jnp.ndarray]
        A tuple containing all parameter arrays.
    """
    params: Tuple[jnp.ndarray] = struct.field(
        default_factory=tuple,
        pytree_node=True
    )

    def extend(
        self,
        values: Union[
            Iterable[jnp.ndarray],
            Iterable[dict],
            'ModuleParams'
        ]
    ) -> 'ModuleParams':
        """
        Returns a new ModuleParams instance with the values extended.

        Parameters
        ----------
        values : Union[Iterable[jnp.ndarray], Iterable[dict], ModuleParams]
            The values to extend the params tuple. Can be an iterable
            of jnp.ndarray, an iterable of dict or another ModuleParams.

        Returns
        -------
        ModuleParams
            A new instance with the updated params.
        """
        if isinstance(values, ModuleParams):
            new_params = self.params + (values.params,)
        elif isinstance(values, dict):
            new_params = self.params + (values,)
        else:
            new_params = self.params + tuple(values)

        return self.replace(params=new_params)


@struct.dataclass
class BatchStats(ModuleParams):
    """
    Dataclass storing classical module batch statistics 
    as a tuple of JAX numpy arrays.

    Attributes
    ----------
    params : Tuple[jnp.ndarray]
        A tuple containing all batch statistics arrays.
    """


@struct.dataclass
class Updates(ModuleParams):
    """
    Dataclass storing classical modules updates
    as a tuple of JAX numpy arrays.

    Attributes
    ----------
    params : Tuple[jnp.ndarray]
        A tuple containing all parameter arrays updates.
    """
