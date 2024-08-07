"""
Module providing functionalities of SPEA algorithm.
"""
from typing import List
from typing import Tuple

import numpy as np
from qiml.qml.ansatz_optimization.tape import OperationsTape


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
    c_point = np.random.randint(0, len(parent1.op_tape) - 1)

    offspring_tape_1 = parent1.op_tape[
        :c_point] + parent2.op_tape[c_point:]
    offspring_tape_2 = parent2.op_tape[
        :c_point] + parent1.op_tape[c_point:]

    offspring1 = parent1.copy()
    offspring1.new_operations(op_tape=offspring_tape_1)
    offspring2 = parent2.copy()
    offspring2.new_operations(op_tape=offspring_tape_2)

    return offspring1, offspring2


def _domination(
    obj1: List[float],
    obj2: List[float],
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
    return all(
        o1 <= o2 for o1, o2 in zip(obj1, obj2)) and any(
            o1 < o2 for o1, o2 in zip(obj1, obj2)
    )


def _compute_pareto_strength(
    population: List[OperationsTape],
    objectives: np.ndarray
) -> np.ndarray:
    """
    Computes the Pareto strength of each individual in the population. The
    Pareto strength of an individual is the number of other individuals
    it dominates.

    Parameters
    ----------
    population : List[OperationsTape]
        The list of individuals in the population.
    objectives : np.ndarray
        The array of objective vectors corresponding to the population.

    Returns
    -------
    np.ndarray
        An array of strengths, where the i-th entry is the strength
        of the i-th individual.
    """
    strength = np.zeros(len(population))
    for i in range(len(population)):
        for j in range(len(population)):
            if i != j and _domination(objectives[i], objectives[j]):
                strength[i] += 1
    return strength


def compute_fitness(
    population: List[OperationsTape],
    objectives: np.ndarray
) -> np.ndarray:
    """
    Computes the fitness of each individual in the population based
    on the Pareto strength. The fitness of an individual is the sum of
    the strengths of all individuals that dominate it.

    Parameters
    ----------
    population : List[OperationsTape]
        The list of individuals in the population.
    objectives : np.ndarray
        The array of objective vectors corresponding to the population.

    Returns
    -------
    np.ndarray
        An array of fitness values, where the i-th entry is the fitness
        of the i-th individual.
    """
    strength = _compute_pareto_strength(
        population=population, objectives=objectives)

    fitness = np.zeros(len(population))
    for i in range(len(population)):
        fitness[i] = sum(
            strength[j] for j in range(len(population))
            if _domination(objectives[j], objectives[i])
        )
    return fitness
