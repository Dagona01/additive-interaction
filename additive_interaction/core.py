"""Additive interaction measures (RERI, AP, SI) from a logistic model.

Delta-method confidence intervals follow Hosmer and Lemeshow (1992) and
Andersson et al. (2005). Odds ratios approximate risk ratios only when the
outcome is rare; say so when you report results.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

Z95 = 1.959963984540054


def fit_logistic(X, y, max_iter: int = 100, tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a logistic regression by Newton-Raphson. Returns (beta, covariance).

    X must already contain an intercept column. Raises RuntimeError if the
    fit does not converge (for example under complete separation).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        w = p * (1.0 - p)
        grad = X.T @ (y - p)
        hess = X.T @ (X * w[:, None])
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("Logistic fit did not converge (possible separation).")
    p = 1.0 / (1.0 + np.exp(-(X @ beta)))
    w = p * (1.0 - p)
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    return beta, cov


def _terms(b: np.ndarray) -> Tuple[float, float, float, float]:
    b1, b2, b3 = b
    return b1, b2, b3, b1 + b2 + b3


def reri(b: np.ndarray) -> float:
    b1, b2, _, s = _terms(b)
    return math.exp(s) - math.exp(b1) - math.exp(b2) + 1.0


def ap(b: np.ndarray) -> float:
    b1, b2, _, s = _terms(b)
    return 1.0 - (math.exp(b1 - s) + math.exp(b2 - s) - math.exp(-s))


def ln_si(b: np.ndarray) -> float:
    b1, b2, _, s = _terms(b)
    return math.log(math.exp(s) - 1.0) - math.log(math.exp(b1) + math.exp(b2) - 2.0)


def grad_reri(b: np.ndarray) -> np.ndarray:
    b1, b2, _, s = _terms(b)
    return np.array([math.exp(s) - math.exp(b1), math.exp(s) - math.exp(b2), math.exp(s)])


def grad_ap(b: np.ndarray) -> np.ndarray:
    b1, b2, _, s = _terms(b)
    e = math.exp(-s)
    g_f = np.array([-math.exp(b2 - s) + e, -math.exp(b1 - s) + e,
                    -math.exp(b1 - s) - math.exp(b2 - s) + e])
    return -g_f


def grad_ln_si(b: np.ndarray) -> np.ndarray:
    b1, b2, _, s = _terms(b)
    a = math.exp(s) / (math.exp(s) - 1.0)
    big_e = math.exp(b1) + math.exp(b2) - 2.0
    return np.array([a - math.exp(b1) / big_e, a - math.exp(b2) / big_e, a])


def interaction_measures(beta: Sequence[float], cov, i_a: int, i_b: int, i_ab: int,
                         z: float = Z95) -> Dict[str, Dict[str, Optional[float]]]:
    """Return odds ratios, RERI, AP and SI with delta-method confidence intervals.

    i_a, i_b, i_ab are the positions of the exposure A, exposure B and A*B
    coefficients in beta (and the matching rows and columns of cov).
    """
    beta = np.asarray(beta, dtype=float)
    cov = np.asarray(cov, dtype=float)
    idx = [i_a, i_b, i_ab]
    b = beta[idx]
    v = cov[np.ix_(idx, idx)]
    out: Dict[str, Dict[str, Optional[float]]] = {}

    def or_row(vec, est):
        se = math.sqrt(float(vec @ v @ vec))
        lin = float(vec @ b)
        return {"estimate": est, "lower": math.exp(lin - z * se), "upper": math.exp(lin + z * se)}

    out["OR_A_only"] = or_row(np.array([1.0, 0.0, 0.0]), math.exp(b[0]))
    out["OR_B_only"] = or_row(np.array([0.0, 1.0, 0.0]), math.exp(b[1]))
    out["OR_A_and_B"] = or_row(np.array([1.0, 1.0, 1.0]), math.exp(b.sum()))

    for name, f, g in (("RERI", reri, grad_reri), ("AP", ap, grad_ap)):
        est = f(b)
        grad = g(b)
        se = math.sqrt(float(grad @ v @ grad))
        out[name] = {"estimate": est, "lower": est - z * se, "upper": est + z * se}

    s = b.sum()
    denom = math.exp(b[0]) + math.exp(b[1]) - 2.0
    if math.exp(s) > 1.0 and denom > 0.0:
        est = ln_si(b)
        grad = grad_ln_si(b)
        se = math.sqrt(float(grad @ v @ grad))
        out["SI"] = {"estimate": math.exp(est), "lower": math.exp(est - z * se), "upper": math.exp(est + z * se)}
    else:
        out["SI"] = {"estimate": None, "lower": None, "upper": None}
    return out
