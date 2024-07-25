
"""
Module providing dataclasses for hybrid model parameters.
"""
from functools import wraps

from typing import Any
from typing import Dict

from flax.struct import field
from flax.struct import dataclass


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
    def make_method(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            return method(self.params, *args, **kwargs)
        return wrapper

    cls.__getitem__ = make_method(dict.__getitem__)
    cls.__setitem__ = make_method(dict.__setitem__)
    cls.__delitem__ = make_method(dict.__delitem__)
    cls.__contains__ = make_method(dict.__contains__)
    cls.keys = make_method(dict.keys)
    cls.values = make_method(dict.values)
    cls.items = make_method(dict.items)
    return cls


@dict_like
@dataclass
class ClassicalParams:
    """
    Parameters of classical components in a hybrid model.

    Attributes
    ----------
    params : dict
        A dictionary of classical parameters.
    """
    params: Dict[str, Any] = field(default_factory=dict)


@dict_like
@dataclass
class BatchStats:
    """
    Batch statistics for a classical components in a hybrid model.

    Attributes
    ----------
    params : dict
        A dictionary of batch statistics.
    """
    params: Dict[str, Any] = field(default_factory=dict)


@dict_like
@dataclass
class QuantumParams:
    """
    Parameters of quantum components in a hybrid model.

    Attributes
    ----------
    params : dict
        A dictionary of quantum parameters.
    """
    params: Dict[str, Any] = field(default_factory=dict)
