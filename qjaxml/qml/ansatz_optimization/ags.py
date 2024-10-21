"""
Module providing quantum ansatz optimization algorithm based on
Strength Pareto Evolutionary Algorithm (SPEA)
"""
import time
from typing import List
from typing import Optional
from pathlib import Path

import jax
import numpy as np
from jaxlib.xla_extension import Device

from qjaxml.core.modules import QuantumModule
from qjaxml.qml.circ.ansatz import Ansatz
from qjaxml.qml.circ.data_encoding import AngleEmbedding
from qjaxml.qml.circ.data_encoding import FeatureMap
from qjaxml.qml.analysis.fisher import FisherInformationMatrix

from qjaxml.qml.ansatz_optimization.tape import OperationsTape
from qjaxml.qml.ansatz_optimization.metaheuristic import crossover
from qjaxml.qml.ansatz_optimization.metaheuristic import evaluate_population
from qjaxml.qml.ansatz_optimization.serialization import save_tapes
from qjaxml.utils.logging import Logger

logger = Logger("AGS")


class AnsatzGeneticSearch:
    """
    A class to perform genetic search for optimizing quantum ansatz
    using Strength Pareto Evolutionary Algorithm (SPEA).

    Parameters
    ----------
    num_qubits : int
        The number of qubits in the quantum circuit.
    dataset : jax.Array
        The dataset to be used for training the quantum model.
    c_gates_ratio : float
        The ratio of controlled gates to be used in the circuit.
    mutation_rate : Optional[float]
        The mutation rate for the genetic algorithm, default is 0.1.
    r_gates_factor : Optional[float]
        The factor to determine the number of rotation gates, default is 1.0.
    feature_map : Optional[FeatureMap]
        The feature map to be used in the quantum model, default is None.
    jax_device : Optional[Device]
        The device to be used for JAX computations, default is cuda device.
    """
    def __init__(
        self,
        num_qubits: int,
        dataset: jax.Array,
        c_gates_ratio: float,
        mutation_rate: Optional[float] = 0.1,
        r_gates_factor: Optional[float] = 1.0,
        feature_map: Optional[FeatureMap] = None,
        jax_device: Optional[Device] = jax.devices("cuda")[0]
    ) -> None:
        self._num_qubits = num_qubits
        self._dataset = dataset
        self._device = jax_device

        self._tape_args = {
            "num_qubits": num_qubits,
            "c_gates_ratio": c_gates_ratio,
            "r_gates_factor": r_gates_factor,
            "mutation_rate": mutation_rate
        }

        if feature_map is None:
            self._f_map = AngleEmbedding(num_qubits)
        else:
            self._f_map = feature_map

    def _objective(
        self,
        tape: OperationsTape
    ) -> jax.Array:
        """
        Computes the objective values for a given operations tape.

        The objective values are computed using the Fisher Information Matrix
        statistics of a quantum model built from the given operations tape.

        Parameters
        ----------
        tape : OperationsTape
            The operations tape to evaluate.

        Returns
        -------
        jax.Array
            The objective values computed from the FIM statistics.
        """
        def _objectives(trace, diag_var, entropy):
            return trace, -diag_var, entropy

        # Create Fisher Information Matrix with QuantumModule using
        # operations from the provided tape
        fim = FisherInformationMatrix(
            module=QuantumModule(
                self._num_qubits,
                ansatz=Ansatz(
                    self._num_qubits,
                    num_params=tape.num_params,
                    variational_form=tape.op_tape
                ),
                feature_map=self._f_map
            ),
            data=self._dataset,
            jax_device=self._device
        )

        # Retrieve statistics from the FIM and compute the objectives
        return _objectives(**fim.get_stats())

    def _warmup(
        self,
        size: int,
        warmup_rounds: int
    ) -> List[OperationsTape]:
        """
        Generates an initial population by performing warmup rounds.
        During each warmup round, a new population is generated and
        evaluated, and the top individuals from each round are retained
        to form the warmup population.

        Parameters
        ----------
        size : int
            The size of the population to be generated.
        warmup_rounds : int
            The number of warmup rounds to perform.

        Returns
        -------
        List[OperationsTape]
            The final warmup population.
        """
        logger.info("Starting warmup rounds...")

        warmup_population = []
        samples_per_round = size // warmup_rounds

        for _ in range(warmup_rounds):
            # Generate a new population for this round
            round_population = [
                OperationsTape(**self._tape_args) for _ in range(size)
            ]

            # Evaluate the round population and extend the warmup population
            round_population, _ = evaluate_population(
                objective_fn=self._objective,
                population=round_population,
                return_size=samples_per_round
            )
            warmup_population.extend(round_population)

        # Return the final warmup population
        return warmup_population

    def run(
        self,
        n_generations: int,
        population_size: Optional[int] = 100,
        warmup_rounds: Optional[int] = 5,
        n_best_return: Optional[int] = 1,
        save_path: Optional[Path] = None
    ) -> OperationsTape:
        """
        Runs the genetic search algorithm for a specified number of
        generations. The algorithm iteratively evaluates, selects,
        and reproduces individuals in the population to find the
        optimized quantum ansatz.

        Parameters
        ----------
        n_generations : int
            The number of generations to run the algorithm for.
        population_size : Optional[int]
            The size of the population, default is 100.
        warmup_rounds : Optional[int]
            The number of warmup rounds to perform, default is 5.
        n_best_return : Optional[int]
            The number of best individuals to return, default is 1.
        save_path : Optional[Path]
            The path where to save the best tapes.

        Returns
        -------
        OperationsTape
            The best individual(s) found by the algorithm.
        """
        # Create initial population
        population = self._warmup(
            size=population_size, warmup_rounds=warmup_rounds)

        logger.info("Starting ansatz evolutionary search...")
        for gen in range(n_generations):
            time_start = time.time()

            # Evaluate fitness of the population
            population, best = evaluate_population(
                objective_fn=self._objective,
                population=population,
                return_size=len(population) // 4
            )

            # Reproduce to fill the population
            new_population = population.copy()
            while len(new_population) < population_size:
                # Select two random individuals
                parents_idx = np.random.choice(
                    len(population), size=2, replace=False)

                # Make a crossover of two individuals
                offspring1, offspring2 = crossover(
                    parent1=population[parents_idx[0]],
                    parent2=population[parents_idx[1]])

                # Add offsprings to the new population
                new_population.append(offspring1.mutate_tape())
                if len(new_population) < population_size:
                    new_population.append(offspring2.mutate_tape())

            # Update population ensuring that best is not mutated
            population = new_population
            new_population[
                np.random.randint(len(new_population))] = best

            logger.info(
                f"Generation {gen + 1} - "
                f"Best objectives: "
                f"{[f'{float(o):.5f}' for o in self._objective(best)]} - "
                f"time/gen: {time.time() - time_start:.3f} sec"
            )

        # Evaluate the final population's fitness
        best_individuals, _ = evaluate_population(
            objective_fn=self._objective,
            population=population,
            return_size=n_best_return
        )

        logger.success("Ansatz evolutionary search finished!")

        # If save_path is given savew the best tapes
        if save_path is not None:
            save_tapes(tapes=best_individuals, path=save_path)

        return best_individuals
