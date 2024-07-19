from jax.tree_util import register_pytree_node_class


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
        return [], {
            'CLASSICAL': self.CLASSICAL,
            'QUANTUM': self.QUANTUM
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)
