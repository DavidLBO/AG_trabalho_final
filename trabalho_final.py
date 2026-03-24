"""
Genetic Algorithm for Study Group Formation.

Implements a genetic algorithm based on the paper:
"Uma Abordagem Baseada em Algoritmo Genético para Formação de Grupos de Estudos em Ambientes Virtuais de Aprendizagem".

Group: Davi S. Bezerra, David L. B. de Oliveira, Gabriel F. Feitosa, Gabrielle A. Rodrigues, Guilherme T. Francisco
"""

from __future__ import annotations

import numpy as np


class GeneticGrouping:
    """Genetic algorithm for grouping students based on similarity."""

    def __init__(self, data: np.ndarray, num_groups: int) -> None:
        """
        Initialize the genetic algorithm.

        Parameters
        ----------
        data : np.ndarray
            Matrix (K x P) where K = number of students,
            P = number of features.
        num_groups : int
            Number of groups to form.
        """
        self.data = np.array(data, dtype=float)
        self.num_groups = num_groups
        self.num_students = self.data.shape[0]

        self.normalized_data = self._normalize(self.data)

    @staticmethod
    def _normalize(data: np.ndarray) -> np.ndarray:
        """
        Normalize data to [0, 1].

        Parameters
        ----------
        data : np.ndarray
            Input data.

        Returns
        -------
        np.ndarray
            Normalized data.
        """
        min_vals = data.min(axis=0)
        max_vals = data.max(axis=0)

        return (data - min_vals) / (max_vals - min_vals + 1e-8)

    def _init_population(self, size: int) -> np.ndarray:
        """
        Generate initial population.

        Parameters
        ----------
        size : int
            Population size.

        Returns
        -------
        np.ndarray
            Population matrix.
        """
        return np.random.randint(
            1, self.num_groups + 1, size=(size, self.num_students)
        )

    def _fitness(self, chromosome: np.ndarray) -> float:
        """
        Compute fitness of a chromosome.

        Parameters
        ----------
        chromosome : np.ndarray
            Group assignment vector.

        Returns
        -------
        float
            Fitness value.
        """
        total_distance = 0.0

        for group_id in range(1, self.num_groups + 1):
            members = self.normalized_data[chromosome == group_id]

            if len(members) == 0:
                continue

            centroid = members.mean(axis=0)
            distances = np.linalg.norm(members - centroid, axis=1)

            total_distance += distances.sum()

        beta = 100.0
        return beta / (1.0 + total_distance)

    def _selection(
        self, population: np.ndarray, fitnesses: np.ndarray
    ) -> np.ndarray:
        """
        Perform roulette wheel selection.

        Parameters
        ----------
        population : np.ndarray
            Current population.
        fitnesses : np.ndarray
            Fitness values.

        Returns
        -------
        np.ndarray
            Selected population.
        """
        probabilities = fitnesses / fitnesses.sum()
        indices = np.random.choice(
            len(population), size=len(population), p=probabilities
        )
        return population[indices]

    def _crossover(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray,
        pc: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Perform uniform crossover.

        Parameters
        ----------
        parent1 : np.ndarray
        parent2 : np.ndarray
        pc : float
            Crossover probability.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Two offspring.
        """
        if np.random.rand() > pc:
            return parent1.copy(), parent2.copy()

        mask = np.random.randint(0, 2, size=len(parent1))

        child1 = np.where(mask == 0, parent1, parent2)
        child2 = np.where(mask == 0, parent2, parent1)

        return child1, child2

    def _mutate(self, chromosome: np.ndarray, pm: float) -> np.ndarray:
        """
        Perform mutation.

        Parameters
        ----------
        chromosome : np.ndarray
        pm : float
            Mutation probability.

        Returns
        -------
        np.ndarray
            Mutated chromosome.
        """
        for i in range(len(chromosome)):
            if np.random.rand() < pm:
                new_value = np.random.randint(1, self.num_groups + 1)

                while new_value == chromosome[i]:
                    new_value = np.random.randint(
                        1, self.num_groups + 1
                    )

                chromosome[i] = new_value

        return chromosome

    def run(
        self,
        generations: int = 100,
        population_size: int = 100,
        pc: float = 0.1,
        pm: float = 0.03,
    ) -> tuple[np.ndarray, float]:
        """
        Execute the genetic algorithm.

        Parameters
        ----------
        generations : int
        population_size : int
        pc : float
            Crossover probability.
        pm : float
            Mutation probability.

        Returns
        -------
        tuple[np.ndarray, float]
            Best solution and its fitness.
        """
        population = self._init_population(population_size)

        best_solution = None
        best_fitness = -np.inf

        for _ in range(generations):
            fitnesses = np.array(
                [self._fitness(ind) for ind in population]
            )

            elite_idx = np.argmax(fitnesses)
            elite = population[elite_idx].copy()

            if fitnesses[elite_idx] > best_fitness:
                best_fitness = fitnesses[elite_idx]
                best_solution = elite.copy()

            selected = self._selection(population, fitnesses)

            new_population = []

            for i in range(0, population_size, 2):
                parent1 = selected[i]
                parent2 = selected[i + 1]

                child1, child2 = self._crossover(parent1, parent2, pc)

                child1 = self._mutate(child1, pm)
                child2 = self._mutate(child2, pm)

                new_population.extend([child1, child2])

            population = np.array(new_population)

            # Elitism: preserve best individual
            population[0] = elite

        return best_solution, best_fitness


def main() -> None:
    """Run example usage of the genetic algorithm."""
    # np.random.seed(42)

    # Example dataset: [idade, disciplina, tempo, hora]
    data = np.column_stack(
        [
            np.random.randint(10, 60, 100),
            np.random.randint(1, 5, 100),
            np.random.randint(1, 90, 100),
            np.random.randint(0, 24, 100),
        ]
    )

    ga = GeneticGrouping(data, num_groups=5)

    solution, fitness = ga.run()

    print("Best solution (group assignments):")
    print(solution)
    print("\nBest fitness:")
    print(fitness)

if __name__ == "__main__":
    main()