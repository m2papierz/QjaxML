"""
Module providing dataclasses for modules parameters.
"""
from typing import List
from typing import Any

from flax import struct


def list_like(cls):
    """
    Decorator that adds list-like behavior to a class.

    Parameters
    ----------
    cls : class
        The class to be decorated.

    Returns
    -------
    class
        The decorated class with list methods.
    """
    def make_method(_method):
        def method(self, *args, **kwargs):
            return getattr(self.params, _method)(*args, **kwargs)
        return method

    # Overriding the __getitem__ method to handle list of indices
    def __getitem__(self, index):
        if isinstance(index, (list, tuple)):
            return [self.params[i] for i in index]
        return self.params[index]

    # Assigning the custom __getitem__ method to the class
    cls.__getitem__ = __getitem__

    for _method in [
        '__setitem__', '__delitem__', '__len__', '__iter__',
        'append', 'extend', 'insert', 'remove', 'index'
    ]:
        setattr(cls, _method, make_method(_method))

    return cls


@list_like
@struct.dataclass
class ModuleParams:
    """
    Dataclass storing parameters of the module.

    Attributes
    ----------
    params : List[Any]
        A list with module parameters.
    """
    params: List[Any] = struct.field(
        default_factory=list, pytree_node=True)

    def as_list(self):
        """Returns the entire params list."""
        return self.params


@struct.dataclass
class BatchStats(ModuleParams):
    """
    Dataclass storing classical module batch statistics.

    Attributes
    ----------
    params : List[Any]
        A list with batch statistics.
    """


@struct.dataclass
class Updates(ModuleParams):
    """
    Dataclass storing classical modules updates.

    Attributes
    ----------
    params : List[Any]
        A list with classical modules updates.
    """
