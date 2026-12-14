"""Permutation genetic algorithm for symmetric Euclidean TSP."""
from pathlib import Path
import numpy as np


def read_tsp(path):
    """Read a TSPLIB EUC_2D coordinate instance, preserving node IDs."""
    header, nodes = {}, []
    reading = False
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line == "EOF":
            break
        if line == "NODE_COORD_SECTION":
            reading = True
        elif reading and line:
            node, x, y = line.split()
            nodes.append((int(node), float(x), float(y)))
        elif ":" in line:
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()
    if header.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
        raise ValueError("Only EUC_2D instances are supported")
    if len(nodes) < 2 or len(nodes) != int(header["DIMENSION"]):
        raise ValueError("Invalid node count")
    ids = np.array([n[0] for n in nodes])
    coords = np.array([n[1:] for n in nodes])
    if len(set(ids)) != len(ids) or not np.isfinite(coords).all():
        raise ValueError("Invalid node IDs or coordinates")
    return ids, coords


def distances(delta, rounded=True):
    d = np.linalg.norm(delta, axis=-1)
    return np.floor(d + 0.5) if rounded else d


def tour_length(coords, route, rounded=True):
    """Length of the closed tour, including the return to the start."""
    points = coords[route]
    return float(distances(points - np.roll(points, -1, axis=0), rounded).sum())


def nearest_neighbor(coords, start, rounded=True):
    remaining = np.ones(len(coords), dtype=bool)
    route = [int(start)]
    remaining[start] = False
    while len(route) < len(coords):
        candidates = np.flatnonzero(remaining)
        d = distances(coords[candidates] - coords[route[-1]], rounded)
        next_city = int(candidates[np.argmin(d)])
        route.append(next_city)
        remaining[next_city] = False
    return np.array(route)


def crossover(a, b, rng):
    """Keep a contiguous segment from a; fill other slots in b's order."""
    lo, hi = sorted(rng.choice(len(a), 2, replace=False))
    child = np.full(len(a), -1, dtype=int)
    child[lo:hi + 1] = a[lo:hi + 1]
    used = set(child[lo:hi + 1])
    child[child == -1] = [node for node in b if node not in used]
    return child


def solve(coords, population_size=40, generations=100, selectivity=0.2,
          crossover_rate=0.5, mutation_rate=0.3, seed=42, rounded=True):
    """Nearest-neighbor seeding, fitness-biased selection and elitism."""
    coords = np.asarray(coords, dtype=float)
    if (coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 2
            or not np.isfinite(coords).all()):
        raise ValueError("Expected at least two finite 2D coordinates")
    if population_size < 2 or generations < 0 or not 0 < selectivity <= 1:
        raise ValueError("Invalid population, generations, or selectivity")
    if not (0 <= crossover_rate <= 1 and 0 <= mutation_rate <= 1):
        raise ValueError("Rates must be between zero and one")
    rng = np.random.default_rng(seed)
    starts = rng.choice(len(coords), min(population_size, len(coords)), replace=False)
    population = [nearest_neighbor(coords, s, rounded) for s in starts]
    while len(population) < population_size:
        population.append(rng.permutation(len(coords)))
    history = []
    for generation in range(generations + 1):
        scores = np.array([tour_length(coords, route, rounded) for route in population])
        best = population[int(scores.argmin())].copy()
        history.append(float(scores.min()))
        if generation == generations:
            break
        weights = scores.max() - scores
        probabilities = weights / weights.sum() if weights.sum() else None
        count = max(2, int(np.ceil(population_size * selectivity)))
        pool = [best] + [population[i] for i in rng.choice(
            population_size, count - 1, p=probabilities)]
        children = [best]
        for _ in range(population_size - 1):
            i, j = rng.integers(len(pool), size=2)
            child = (crossover(pool[i], pool[j], rng) if rng.random() < crossover_rate
                     else pool[i].copy())
            if rng.random() < mutation_rate:
                a, b = rng.choice(len(child), 2, replace=False)
                child[a], child[b] = child[b], child[a]
            children.append(child)
        population = children
    return best, np.array(history)
