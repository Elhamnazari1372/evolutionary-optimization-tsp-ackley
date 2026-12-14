"""Command-line experiments with JSON, CSV and optional plots."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import strategy, tsp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="method", required=True)
    for method in ("tsp", "ackley"):
        p = sub.add_parser(method)
        p.add_argument("--population", type=int, default=40 if method == "tsp" else 100)
        p.add_argument("--generations", type=int, default=100 if method == "tsp" else 1000)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--output", type=Path, default=Path("results") / method)
        p.add_argument("--plot", action="store_true")
        if method == "tsp":
            p.add_argument("instance", type=Path)
            p.add_argument("--raw-distance", action="store_true")
            p.add_argument("--selectivity", type=float, default=0.2)
            p.add_argument("--crossover", type=float, default=0.5)
            p.add_argument("--mutation", type=float, default=0.3)
        else:
            p.add_argument("--dimension", type=int, default=30)
            p.add_argument("--offspring", type=int, default=50)
            p.add_argument("--bound", type=float, default=32)
            p.add_argument("--epsilon", type=float, default=0.01)
            p.add_argument("--target", type=float, default=1e-6)
    args = parser.parse_args()
    config = vars(args).copy()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    if args.method == "tsp":
        ids, coords = tsp.read_tsp(args.instance)
        route, history = tsp.solve(coords, args.population, args.generations,
                                   args.selectivity, args.crossover, args.mutation,
                                   args.seed, not args.raw_distance)
        result = {"route": ids[np.r_[route, route[0]]].tolist(), "cities": len(ids)}
    else:
        x, sigma, history = strategy.solve(args.dimension, args.population, args.offspring,
                                           args.generations, args.bound, args.epsilon,
                                           args.target, args.seed)
        result = {"x": x.tolist(), "sigma": sigma.tolist()}
    result.update(best_objective=float(history[-1]), initial_objective=float(history[0]),
                  generations=len(history) - 1, config=config)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savetxt(args.output / "history.csv", np.column_stack((np.arange(len(history)), history)),
               delimiter=",", header="generation,best_objective", comments="")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot(history)
        ax.set(xlabel="Generation", ylabel="Best objective",
               title="TSP tour length" if args.method == "tsp" else "Ackley convergence")
        fig.tight_layout()
        fig.savefig(args.output / "convergence.png", dpi=180)
        plt.close(fig)
        if args.method == "tsp":
            points = coords[np.r_[route, route[0]]]
            fig, ax = plt.subplots()
            ax.plot(points[:, 0], points[:, 1], ".-", lw=0.7, ms=3)
            ax.set_aspect("equal")
            ax.set(title="Best closed tour", xlabel="x", ylabel="y")
            fig.tight_layout()
            fig.savefig(args.output / "tour.png", dpi=180)
            plt.close(fig)
    print(f"Best objective: {history[-1]:.8g}; results: {args.output}")


if __name__ == "__main__":
    main()
