"""A small, dependency-free genetic algorithm for hyper-parameter tuning.

Implements the loop described in the reference paper (Alshammari, IEEE Access 2024):
initial population -> evaluate fitness -> selection -> crossover -> mutation -> repeat
until the generation budget is spent. Elitism keeps the best individuals unchanged.

Gene types are declared in a search ``space``::

    {"C": ("log", 0.1, 100), "n": ("int", 1, 25), "w": ("choice", ["uniform", "distance"]),
     "alpha": ("float", 0.0, 1.0)}
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

Space = dict[str, tuple]


@dataclass
class GAResult:
    best_params: dict
    best_score: float
    history: list[dict] = field(default_factory=list)  # per generation: best / mean fitness
    evaluations: int = 0


class GeneticTuner:
    def __init__(self, space: Space, fitness: Callable[[dict], float], pop_size: int = 12,
                 generations: int = 6, elite_frac: float = 0.2, crossover_rate: float = 0.8,
                 mutation_rate: float = 0.25, tournament: int = 3, seed: int = 42):
        self.space, self.fitness = space, fitness
        self.pop_size, self.generations = pop_size, generations
        self.n_elite = max(1, round(elite_frac * pop_size))
        self.crossover_rate, self.mutation_rate, self.tournament = crossover_rate, mutation_rate, tournament
        self.rng = random.Random(seed)
        self._cache: dict[tuple, float] = {}

    # ---------------------------------------------------------------- genes
    def _random_gene(self, spec):
        kind = spec[0]
        if kind == "int":
            return self.rng.randint(spec[1], spec[2])
        if kind == "float":
            return self.rng.uniform(spec[1], spec[2])
        if kind == "log":
            return math.exp(self.rng.uniform(math.log(spec[1]), math.log(spec[2])))
        if kind == "choice":
            return self.rng.choice(spec[1])
        raise ValueError(f"unknown gene type {kind!r}")

    def _random_individual(self) -> dict:
        return {k: self._random_gene(s) for k, s in self.space.items()}

    def _key(self, ind: dict) -> tuple:
        return tuple((k, round(v, 6) if isinstance(v, float) else (tuple(v) if isinstance(v, list) else v))
                     for k, v in ind.items())

    def _score(self, ind: dict) -> float:
        k = self._key(ind)
        if k not in self._cache:
            try:
                self._cache[k] = float(self.fitness(ind))
            except Exception:  # an invalid parameter combination is simply a bad individual
                self._cache[k] = -1.0
        return self._cache[k]

    # ---------------------------------------------------------------- operators
    def _select(self, scored):
        group = self.rng.sample(scored, min(self.tournament, len(scored)))
        return max(group, key=lambda t: t[0])[1]

    def _crossover(self, a: dict, b: dict) -> dict:
        if self.rng.random() > self.crossover_rate:
            return dict(a)
        return {k: (a[k] if self.rng.random() < .5 else b[k]) for k in self.space}

    def _mutate(self, ind: dict) -> dict:
        out = dict(ind)
        for k, spec in self.space.items():
            if self.rng.random() < self.mutation_rate:
                out[k] = self._random_gene(spec)
        return out

    # ---------------------------------------------------------------- main loop
    def run(self, seeds: list[dict] | None = None) -> GAResult:
        pop = [dict(s) for s in (seeds or [])][: self.pop_size]
        while len(pop) < self.pop_size:
            pop.append(self._random_individual())
        history = []
        for gen in range(self.generations):
            scored = sorted(((self._score(i), i) for i in pop), key=lambda t: -t[0])
            history.append({"generation": gen + 1, "best": scored[0][0],
                            "mean": sum(s for s, _ in scored) / len(scored)})
            if gen == self.generations - 1:
                break
            nxt = [dict(i) for _, i in scored[: self.n_elite]]  # elitism
            while len(nxt) < self.pop_size:
                nxt.append(self._mutate(self._crossover(self._select(scored), self._select(scored))))
            pop = nxt
        best_score, best = max(((self._score(i), i) for i in pop), key=lambda t: t[0])
        return GAResult(best_params=best, best_score=best_score, history=history, evaluations=len(self._cache))
