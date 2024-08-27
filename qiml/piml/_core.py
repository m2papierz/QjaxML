from plum import Dispatcher
from flax import struct

dispatch = Dispatcher()


def operator(method_name: str = None, cls_name: type = None):
    """
    Decorator that registers a function to a specific operator method
    and binds it to the dispatch mechanism for the specified class.

    Parameters
    ----------
    method_name : str
        The name of the operator method to register (e.g., '__add__').
    cls_name : type
        The class to which the operator method should be added.
    """
    def decorator(func):
        # Create a dispatch object from the function
        dispatch_func = dispatch(func)

        # Assign the dispatch function to the method of the specified class
        setattr(cls_name, method_name, dispatch_func)

        return dispatch_func
    return decorator


@struct.dataclass
class Field:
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

    def __add__(self, other):
        raise NotImplementedError(
            f"__add__ not implemented for {type(self)} and {type(other)}")

    def __radd__(self, other):
        raise NotImplementedError(
            f"__radd__ not implemented for {type(self)} and {type(other)}")

    def __sub__(self, other):
        raise NotImplementedError(
            f"__sub__ not implemented for {type(self)} and {type(other)}")

    def __rsub__(self, other):
        raise NotImplementedError(
            f"__rsub__ not implemented for {type(self)} and {type(other)}")

    def __mul__(self, other):
        raise NotImplementedError(
            f"__mul__ not implemented for {type(self)} and {type(other)}")

    def __rmul__(self, other):
        raise NotImplementedError(
            f"__rmul__ not implemented for {type(self)} and {type(other)}")

    def __pow__(self, other):
        raise NotImplementedError(
            f"__pow__ not implemented for {type(self)} and {type(other)}")

    def __rpow__(self, other):
        raise NotImplementedError(
            f"__rpow__ not implemented for {type(self)} and {type(other)}")

    def __truediv__(self, other):
        raise NotImplementedError(
            f"__truediv__ not implemented for {type(self)} and {type(other)}")

    def __rtruediv__(self, other):
        raise NotImplementedError(
            f"__rtruediv__ not implemented for {type(self)} and {type(other)}")

    def __neg__(self):
        raise NotImplementedError(f"__neg__ not implemented for {type(self)}")
