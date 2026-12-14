# Evolutionary Optimization: TSP and Ackley

Python implementations of two evolutionary computation approaches for combinatorial and continuous optimization.

- **Genetic algorithm (GA):** Traveling Salesman Problem (TSP), using nearest-neighbor initialization, fitness-biased parent selection, permutation-preserving crossover, swap mutation, and elitism.
- **Evolution strategy (ES):** Continuous Ackley function minimization using global recombination, self-adaptive Gaussian mutation, and elitist (mu + lambda) selection.

## Results

Reproducible examples (seed 42; Python 3.10, NumPy 2.2.3):

| Experiment | Population | Generations | Initial objective | Final objective |
|---|---:|---:|---:|---:|
| Synthetic 12-city TSP | 40 | 100 | 40 | 39 |
| 30-dimensional Ackley | 100 | 1,000 | 20.5300 | 0.1345 |

These are demonstration runs, not claims of optimality or benchmark superiority. Ackley's known global minimum is zero; the example did not reach the configured tolerance.

### Traveling Salesman Problem

![Closed tour](examples/tsp/tour.png)

![TSP convergence](examples/tsp/convergence.png)

A route is a permutation of the node indices. Its objective is the sum of the edge lengths, including the return to the starting city. By default, Euclidean distances follow TSPLIB's EUC_2D rounding convention; use `--raw-distance` for unrounded distances.

### Evolution strategy

![Ackley convergence](examples/ackley/convergence.png)

Each individual contains a decision vector and a positive mutation step-size vector. Mutation applies a shared Gaussian perturbation and coordinate-specific Gaussian perturbations in log step-size space. Parents and offspring compete together for the next population. The objective is the standard continuous Ackley function.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run experiments

From the repository root:

```bash
python -m evolutionary tsp data/demo.tsp --population 40 --generations 100 --seed 42 --plot
python -m evolutionary ackley --dimension 30 --population 100 --offspring 50 --generations 1000 --seed 42 --plot
```

Each experiment writes a JSON summary, a convergence CSV, and (with `--plot`) PNG figures under `results/`. The TSP output contains the actual node IDs in a closed tour; Ackley output contains the best vector and step sizes.

The `data/` directory includes the original TSP input instances (`city1.tsp`, `city2.tsp`, `city3.tsp`, `zi929.tsp`, and `ar9152.tsp`) and a small synthetic smoke-test instance. The original coordinate files retain their source headers and are derived from National Imagery and Mapping Agency data. The country benchmarks are documented in the [University of Waterloo National TSP collection](https://www.math.uwaterloo.ca/tsp/world/summary.html). The original files are included as benchmark inputs, not claimed as original data.

```bash
python -m evolutionary tsp data/zi929.tsp --population 200 --generations 1000 --seed 42 --plot
python -m evolutionary tsp data/ar9152.tsp --population 200 --generations 1000 --seed 42 --plot
```

Large instances may take considerable time because nearest-neighbor initialization performs repeated distance calculations. The implementation avoids storing a dense pairwise distance matrix.

## Repository layout

```text
evolutionary/
  tsp.py           Genetic algorithm and TSPLIB coordinate parser
  strategy.py      Evolution strategy and Ackley objective
  __main__.py      Command-line interface and experiment export
data/
  *.tsp            Original benchmark and synthetic demonstration instances
examples/          Reproducible example results and figures
tests/             Automated correctness and reproducibility tests
.github/workflows/ GitHub Actions continuous integration
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover closed-tour distances, EUC_2D rounding, valid permutations, deterministic seeds, elitist convergence, Ackley evaluation, and mutation bounds.

## Implementation notes

Implementation highlights:
- Closed-tour fitness and TSPLIB-compatible distances; raw Euclidean distances remain configurable.
- Fixed population size, valid permutations, evaluation of the final generation, and robust selection even when all candidate scores are equal.
- Reproducible randomness and configurable experiment parameters.
- Continuous Ackley fitness rather than integer truncation, unbiased recombination, positive step sizes, bounded mutation and a finite iteration budget.
- Example outputs are generated from the current implementation.



