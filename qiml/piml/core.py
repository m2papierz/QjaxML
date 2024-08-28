"""
Module providing core functionalities for the physics-informed machine learning
module in QIML framework.
"""
from typing import Callable

from plum import Dispatcher
from flax import struct


class Operator:
    """A class for managing operator overloading and function dispatching."""
    def __init__(self):
        self.dispatch = Dispatcher()

    def __call__(self, func: Callable) -> Callable:
        """
        When the operator is used as a decorator, this method is invoked.
        It registers the function in the dispatcher based on its type
        signature.
        """
        return self.dispatch(func)

    def register(self, method_name: str, cls_name: type) -> Callable:
        """
        Registers a function to a specific operator method and binds it to the
        dispatch mechanism for the specified class.

        Parameters
        ----------
        method_name : str
            The name of the operator method to register (e.g., '__add__').
        cls_name : type
            The class to which the operator method should be added.
        """
        def decorator(func):
            # Register the function using the dispatcher
            dispatch_func = self.dispatch(func)

            # Bind the dispatch function to the specified operator method
            # of the class
            setattr(cls_name, method_name, dispatch_func)

            return dispatch_func
        return decorator


operator = Operator()
"""
Decorator for managing operator overloading and function dispatching.

This class is designed to facilitate the registration of functions for
operator overloading in a flexible and dynamic way. It uses a dispatcher
to route function calls based on their type signatures.

Attributes
----------
dispatch : Dispatcher
    An instance of the `Dispatcher` class that handles the registration
    and dispatching of functions.

Methods
-------
__call__(func: Callable) -> Callable
    Registers a function with the dispatcher based on its type signature.
    This method is invoked when the `Operator` instance is used as a
    decorator.

register(method_name: str, cls_name: type) -> Callable
    Registers a function to a specific operator method and binds it to the
    dispatch mechanism for the specified class. This allows the function
    to be used as an overloaded operator method.

Examples
--------
Using `operator` as a decorator:

>>> @operator
... def my_addition(a: int, b: int) -> int:
...     return a + b

Registering an operator method:

>>> @operator.register('__add__', MyClass)
... def my_class_addition(self, other):
...     return MyClass(self.value + other.value)
"""


@operator
def __add__(x, y):
    raise NotImplementedError(
        f"__add__ not implemented for {type(x)} and {type(y)}")


@operator
def __radd__(x, y):
    raise NotImplementedError(
        f"__radd__ not implemented for {type(x)} and {type(y)}")


@operator
def __sub__(x, y):
    raise NotImplementedError(
        f"__sub__ not implemented for {type(x)} and {type(y)}")


@operator
def __rsub__(x, y):
    raise NotImplementedError(
        f"__rsub__ not implemented for {type(x)} and {type(y)}")


@operator
def __mul__(x, y):
    raise NotImplementedError(
        f"__mul__ not implemented for {type(x)} and {type(y)}")


@operator
def __rmul__(x, y):
    raise NotImplementedError(
        f"__rmul__ not implemented for {type(x)} and {type(y)}")


@operator
def __pow__(x, y):
    raise NotImplementedError(
        f"__pow__ not implemented for {type(x)} and {type(y)}")


@operator
def __rpow__(x, y):
    raise NotImplementedError(
        f"__rpow__ not implemented for {type(x)} and {type(y)}")


@operator
def __truediv__(x, y):
    raise NotImplementedError(
        f"__truediv__ not implemented for {type(x)} and {type(y)}")


@operator
def __rtruediv__(x, y):
    raise NotImplementedError(
        f"__rtruediv__ not implemented for {type(x)} and {type(y)}")


@operator
def __neg__(x, y):
    raise NotImplementedError(
        f"__neg__ not implemented for {type(x)} and {type(y)}")


@struct.dataclass
class Field:
    """
    A base class for fields.

    Attributes
    ----------
    dims : int
        The dimension of the field, to be implemented in subclasses.
    is_complex : bool
        Indicates if the field is complex, to be implemented in subclasses.
    is_real : bool
        Indicates if the field is real, derived from `is_complex`.

    Methods
    -------
    on_grid()
        Returns the field values on grid, to be implemented in subclasses.
    """
    @property
    def dims(self):
        """Return the dimension of the field."""
        raise NotImplementedError(
            f"Not implemented for {self.__class__.__name__} field.")

    @property
    def is_complex(self) -> bool:
        """Return whether the field is complex."""
        raise NotImplementedError(
            f"Not implemented for {self.__class__.__name__} field.")

    @property
    def is_real(self) -> bool:
        """Return whether the field is real."""
        return not self.is_complex

    def on_grid(self):
        """The field on the grid points of the domain."""
        raise NotImplementedError(
            f"Not implemented for {self.__class__.__name__} field.")
