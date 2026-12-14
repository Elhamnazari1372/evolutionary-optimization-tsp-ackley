import unittest
from pathlib import Path
import numpy as np
from evolutionary import tsp, strategy


class OptimizationTests(unittest.TestCase):
    def test_closed_tour(self):
        coords = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        self.assertEqual(tsp.tour_length(coords, np.arange(4)), 4)

    def test_rounding(self):
        coords = np.array([[0, 0], [1, 1]])
        self.assertEqual(tsp.tour_length(coords, [0, 1]), 2)
        self.assertAlmostEqual(tsp.tour_length(coords, [0, 1], False), 2 * np.sqrt(2))

    def test_tsp(self):
        ids, coords = tsp.read_tsp(Path(__file__).parents[1] / "data/demo.tsp")
        route, history = tsp.solve(coords, 20, 20)
        self.assertEqual(sorted(route.tolist()), list(range(len(ids))))
        self.assertEqual(history[-1], tsp.tour_length(coords, route))
        self.assertTrue(np.all(np.diff(history) <= 0))
        route2, history2 = tsp.solve(coords, 20, 20)
        np.testing.assert_array_equal(route, route2)
        np.testing.assert_array_equal(history, history2)

    def test_original_benchmarks(self):
        data = Path(__file__).parents[1] / "data"
        for filename, n in [("city1.tsp", 29), ("city2.tsp", 38),
                            ("city3.tsp", 194), ("zi929.tsp", 929),
                            ("ar9152.tsp", 9152)]:
            with self.subTest(instance=filename):
                ids, coords = tsp.read_tsp(data / filename)
                self.assertEqual(len(ids), n)
                self.assertEqual(coords.shape, (n, 2))
                self.assertTrue(np.isfinite(tsp.tour_length(coords, np.arange(n))))
        ids, coords = tsp.read_tsp(data / "city1.tsp")
        route, history = tsp.solve(coords, 10, 5)
        self.assertEqual(sorted(route.tolist()), list(range(len(ids))))
        self.assertEqual(history[-1], tsp.tour_length(coords, route))

    def test_ackley(self):
        self.assertAlmostEqual(strategy.ackley(np.zeros(30)), 0, places=12)
        self.assertGreater(strategy.ackley(np.ones(30)), 0)
        x, sigma, history = strategy.solve(3, 20, 20, 100)
        self.assertTrue(np.all(np.abs(x) <= 32))
        self.assertTrue(np.all(sigma >= 0.01))
        self.assertAlmostEqual(history[-1], strategy.ackley(x))
        self.assertTrue(np.all(np.diff(history) <= 1e-12))
        x2, sigma2, history2 = strategy.solve(3, 20, 20, 100)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(sigma, sigma2)
        np.testing.assert_array_equal(history, history2)


if __name__ == "__main__":
    unittest.main()

