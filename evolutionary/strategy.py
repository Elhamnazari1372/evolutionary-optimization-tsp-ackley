"""Self-adaptive (mu + lambda) evolution strategy for Ackley minimization."""
import numpy as np


def ackley(x):
    x = np.asarray(x, dtype=float)
    return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x**2, axis=-1)))
            - np.exp(np.mean(np.cos(2 * np.pi * x), axis=-1)) + 20 + np.e)


def solve(dimension=30, population_size=100, offspring=50, generations=1000,
          bound=32.0, epsilon=0.01, target=1e-6, seed=42):
    """Global discrete recombination, intermediate sigma recombination,
    log-normal self-adaptation and elitist survivor selection.
    """
    if min(dimension, population_size, offspring) < 1 or generations < 0:
        raise ValueError("Invalid dimension, population, offspring or generations")
    if not 0 < epsilon <= bound or target < 0:
        raise ValueError("Invalid bound, epsilon or target")
    rng = np.random.default_rng(seed)
    x = rng.uniform(-bound, bound, (population_size, dimension))
    sigma = np.maximum(np.abs(rng.normal(size=x.shape)), epsilon)
    tau = 3 / np.sqrt(2 * dimension)
    tau_prime = 3 / np.sqrt(2 * np.sqrt(dimension))
    history = []
    for generation in range(generations + 1):
        scores = ackley(x)
        best = int(scores.argmin())
        history.append(float(scores[best]))
        if generation == generations or scores[best] <= target:
            break
        shape = (offspring, dimension)
        a, b = rng.integers(population_size, size=(2, *shape))
        columns = np.arange(dimension)
        cx = np.where(rng.random(shape) < 0.5, x[a, columns], x[b, columns])
        cs = (sigma[a, columns] + sigma[b, columns]) / 2
        cs = np.clip(cs * np.exp(tau_prime * rng.normal(size=(offspring, 1))
                                + tau * rng.normal(size=shape)), epsilon, 2 * bound)
        cx = np.clip(cx + cs * rng.normal(0, 3, shape), -bound, bound)
        x = np.concatenate((x, cx))
        sigma = np.concatenate((sigma, cs))
        keep = np.argsort(ackley(x), kind="stable")[:population_size]
        x, sigma = x[keep], sigma[keep]
    return x[best].copy(), sigma[best].copy(), np.array(history)
