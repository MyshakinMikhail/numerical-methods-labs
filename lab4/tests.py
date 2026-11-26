"""Проверка порядка методов по точным решениям варианта 14."""

import math
import unittest

from lab4_1_ivp import exact, solve
from lab4_2_bvp import finite_difference, shooting
from ode import interval_count


class Lab4Tests(unittest.TestCase):
    def check_convergence(self, solver, left, target, order):
        errors = []
        for n in (80, 160):
            values = solver(n)
            self.assertEqual(len(values), n + 1)
            errors.append(max(abs(y - target(left + i/n)) for i, y in enumerate(values)))
        observed = math.log2(errors[0] / errors[1])
        self.assertAlmostEqual(observed, order, delta=0.2)

    def test_initial_conditions(self):
        self.assertAlmostEqual(exact(1), 1)
        dx = 1e-5
        self.assertAlmostEqual((exact(1 + dx) - exact(1 - dx))/(2*dx), 1, places=8)
        for method in ("euler", "rk4", "adams"):
            self.assertEqual(solve(10, method)[0], 1)

    def test_ivp_orders(self):
        for method, order in [("euler", 1), ("rk4", 4), ("adams", 4)]:
            with self.subTest(method=method):
                self.check_convergence(lambda n: solve(n, method), 1, exact, order)

    def test_shooting_order(self):
        self.check_convergence(shooting, 0, math.expm1, 4)

    def test_finite_difference_order(self):
        self.check_convergence(finite_difference, 0, math.expm1, 2)

    def test_step(self):
        self.assertEqual(interval_count(0.05, 4), 20)
        for step in (0, -0.1, 0.3, 0.5, math.inf, math.nan):
            with self.subTest(step=step), self.assertRaises(ValueError):
                interval_count(step, 4)


if __name__ == "__main__":
    unittest.main()
