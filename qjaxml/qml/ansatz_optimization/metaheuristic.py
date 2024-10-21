"""
Module providing functionalities of SPEA algorithm.
"""
from typing import List
from typing import Tuple
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from qjaxml.qml.ansatz_optimization.tape import OperationsTape

# pylint: disable=E1102


def crossover(
    parent1: OperationsTape,
    parent2: OperationsTape
) -> Tuple[OperationsTape]:
    """
    Performs a crossover operation between two parent operations tapes.
    The crossover point is chosen randomly, and the offspring inherit
    a combination of the operations from both parents split at the
    crossover point.

    Parameters
    ----------
    parent1 : OperationsTape
        The first parent operations tape.
    parent2 : OperationsTape
        The second parent operations tape.

    Returns
    -------
    Tuple[OperationsTape, OperationsTape]
        A tuple containing the two offspring resulting from the crossover.
    """
    qubits = parent1.num_qubits
    m_rate = parent1.mutation_rate

    # Choose a crossover point avoiding the very start and end
    c_point = np.random.randint(
        1, min(len(parent1.op_tape), len(parent2.op_tape)))

    # Combine the tapes at the crossover point
    offspring_tape_1 = parent1.op_tape[
        :c_point] + parent2.op_tape[c_point:]
    offspring_tape_2 = parent2.op_tape[
        :c_point] + parent1.op_tape[c_point:]

    # Create new offspring objects with the combined tapes
    offspring1 = OperationsTape.from_op_list(
        num_qubits=qubits, mutation_rate=m_rate, op_tape=offspring_tape_1)
    offspring2 = OperationsTape.from_op_list(
        num_qubits=qubits, mutation_rate=m_rate, op_tape=offspring_tape_2)

    return offspring1, offspring2


def _domination(
    obj1: jax.Array,
    obj2: jax.Array,
) -> bool:
    """
    Determines if one objective vector dominates another.

    An objective vector `obj1` is said to dominate `obj2` if:
    - `obj1` is no worse than `obj2` in all objectives, and
    - `obj1` is strictly better than `obj2` in at least one objective.

    Parameters
    ----------
    obj1 : List[float]
        The first objective vector.
    obj2 : List[float]
        The second objective vector.

    Returns
    -------
    bool
        True if `obj1` dominates `obj2`, False otherwise.
    """
    all_less_equal = jnp.all(jnp.less_equal(obj1, obj2))
    any_less = jnp.any(jnp.less(obj1, obj2))
    return jnp.logical_and(all_less_equal, any_less)


def _compute_fitness(
    objectives: jax.Array
) -> jax.Array:
    """
    Computes the fitness of each individual in the population based
    on the Pareto strength. The fitness of an individual is the sum of
    the strengths of all individuals that dominate it.

    Parameters
    ----------
    objectives : jax.Array
        The array of objective vectors corresponding to the population.

    Returns
    -------
    jax.Array
        An array of fitness values, where the i-th entry is the fitness
        of the i-th individual.
    """
    # Compute pairwise domination matrix in one go
    domination_matrix = jax.vmap(
        lambda obj: jax.vmap
        (_domination, in_axes=(None, 0))(obj, objectives)
    )(objectives)

    # Compute strength (number of individuals each one dominates)
    strength = jnp.sum(domination_matrix, axis=1)

    # Compute raw fitness by summing the strength of dominators
    raw_fitness = jnp.matmul(domination_matrix.T, strength)

    return raw_fitness


def evaluate_population(
    objective_fn: Callable,
    population: List[OperationsTape],
    return_size: int
) -> Tuple[List[OperationsTape], OperationsTape]:
    """
    Evaluate the fitness of individuals in a population and select the
    top individuals.

    Parameters
    ----------
    objective_fn : Callable
        A function that takes an individual from the population and
        returns its objective value.
    population : List[OperationsTape]
        A list of individuals to be evaluated. Each individual is
        represented by an `OperationsTape`.
    return_size : int
        The number of top individuals to select from the population
        based on fitness.

    Returns
    -------
    Tuple[List[OperationsTape], OperationsTape]
        - A list of the top `return_size` individuals from the population
        based on fitness.
        - The best individual among the top `return_size` individuals
        based on fitness.
    """
    # Evaluate the fitness of each individual
    objectives = jnp.array(
        [objective_fn(p) for p in population])
    fitness = np.array(_compute_fitness(objectives=objectives))

    # Get the indices of the top individuals (return_size best)
    top_indices = np.argpartition(fitness, return_size)[:return_size]

    # Select the top individuals based on fitness
    out_population = [population[i] for i in top_indices]

    # Identify the best individual from the top selected
    best_individual_index = top_indices[np.argmax(fitness[top_indices])]
    best_individual = population[best_individual_index]

    return out_population, best_individual
