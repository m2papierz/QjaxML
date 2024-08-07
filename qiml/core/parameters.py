
"""
Module providing dataclasses for modules parameters.
"""
from typing import List
from typing import Dict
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
            return getattr(self.items, _method)(*args, **kwargs)
        return method

    for _method in [
        '__getitem__', '__setitem__', '__contains__', '__iter__',
        '__len__', 'append', 'extend', 'insert', 'index',
    ]:
        setattr(cls, _method, make_method(_method))

    return cls


def dict_like(cls):
    """
    Decorator that adds dictionary-like behavior to a class.

    Parameters
    ----------
    cls : class
        The class to be decorated.

    Returns
    -------
    class
        The decorated class with dictionary methods.
    """
    def make_method(_method):
        def method(self, *args, **kwargs):
            return getattr(self.params, _method)(*args, **kwargs)
        return method

    for _method in [
        '__getitem__', '__setitem__', '__delitem__', '__contains__',
        'keys', 'values', 'items', 'get', 'pop', 'popitem', 'update'
    ]:
        setattr(cls, _method, make_method(_method))

    return cls


@dict_like
@struct.dataclass
class ClassicalParams:
    """
    Parameters of the classical module(s).

    Attributes
    ----------
    params : dict
        A dictionary of classical parameters.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


@dict_like
@struct.dataclass
class BatchStats:
    """
    Batch statistics of a classical module(s).

    Attributes
    ----------
    params : dict
        A dictionary of batch statistics.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


@dict_like
@struct.dataclass
class QuantumParams:
    """
    Parameters of the quantum module(s).

    Attributes
    ----------
    params : dict
        A dictionary of quantum parameters.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


@dict_like
@struct.dataclass
class ClassicalUpdates:
    """
    Updates for the classical module(s).

    Attributes
    ----------
    params : dict
        A dictionary of classical parameters.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


@list_like
@struct.dataclass
class ModuleComponents:
    """
    Container with list-like behavior storing hybrid module components.

    Attributes
    ----------
    items : list
        A list of items.
    """
    items: List[Any] = struct.field(default_factory=list)

    def as_list(self):
        """Returns the entire items list."""
        return self.items
