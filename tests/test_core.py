import math
import unittest

import numpy as np

from additive_interaction.core import (ap, fit_logistic, grad_ap, grad_ln_si, grad_reri,
                                       interaction_measures, ln_si, reri)


def numeric_grad(f, b, h=1e-6):
    g = np.zeros(3)
    for i in range(3):
        up, dn = b.copy(), b.copy()
        up[i] += h
        dn[i] -= h
        g[i] = (f(up) - f(dn)) / (2 * h)
    return g


class TestMeasures(unittest.TestCase):
    def test_additive_case_gives_null_values(self):
        or10, or01 = 2.0, 3.0
        or11 = or10 + or01 - 1.0  # exactly additive on the OR scale
        b = np.array([math.log(or10), math.log(or01), math.log(or11 / (or10 * or01))])
        self.assertAlmostEqual(reri(b), 0.0, places=10)
        self.assertAlmostEqual(ap(b), 0.0, places=10)
        self.assertAlmostEqual(math.exp(ln_si(b)), 1.0, places=10)

    def test_analytic_gradients_match_numeric(self):
        b = np.array([0.6, 0.9, 0.3])
        for f, g in ((reri, grad_reri), (ap, grad_ap), (ln_si, grad_ln_si)):
            np.testing.assert_allclose(g(b), numeric_grad(f, b), rtol=1e-5, atol=1e-7)

    def test_si_undefined_when_no_main_effects(self):
        beta = np.array([-2.0, -0.2, -0.1, 0.0])
        cov = np.eye(4) * 0.01
        res = interaction_measures(beta, cov, 1, 2, 3)
        self.assertIsNone(res["SI"]["estimate"])

    def test_intervals_contain_estimates(self):
        beta = np.array([-2.0, 0.7, 0.9, 0.4])
        cov = np.eye(4) * 0.02
        res = interaction_measures(beta, cov, 1, 2, 3)
        for k in ("RERI", "AP", "SI", "OR_A_and_B"):
            self.assertLess(res[k]["lower"], res[k]["estimate"])
            self.assertGreater(res[k]["upper"], res[k]["estimate"])


class TestFit(unittest.TestCase):
    def test_recovers_simulated_coefficients(self):
        rng = np.random.default_rng(2026)
        n = 80000
        a = rng.integers(0, 2, n)
        b = rng.integers(0, 2, n)
        true = np.array([-3.0, 0.7, 0.9, 0.4])
        X = np.column_stack([np.ones(n), a, b, a * b])
        p = 1 / (1 + np.exp(-(X @ true)))
        y = (rng.random(n) < p).astype(float)
        beta, cov = fit_logistic(X, y)
        np.testing.assert_allclose(beta, true, atol=0.12)
        res = interaction_measures(beta, cov, 1, 2, 3)
        true_reri = reri(true[1:])
        self.assertLess(res["RERI"]["lower"], true_reri)
        self.assertGreater(res["RERI"]["upper"], true_reri)


if __name__ == "__main__":
    unittest.main()
