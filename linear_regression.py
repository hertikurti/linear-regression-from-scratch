"""
Regresion linear nga zeroja, vetëm me NumPy.

Dy mënyra për të gjetur koeficientët θ:
1. Ekuacionet normale (Algjebër Lineare):  θ = (XᵀX)⁻¹ Xᵀy
2. Gradient descent (Kalkulus):            θ ← θ − α · ∇MSE(θ)
"""

import numpy as np


def add_intercept(X):
    """Shton një kolonë me 1 në fillim, për termin e lirë (intercept)."""
    return np.column_stack([np.ones(len(X)), X])


class LinearRegressionNormal:
    """Zgjidhja e saktë me ekuacionet normale."""

    def fit(self, X, y):
        Xb = add_intercept(X)
        # Zgjidhim sistemin (XᵀX) θ = Xᵀy, në vend që të llogarisim
        # inversin direkt: është më i shpejtë dhe numerikisht më i qëndrueshëm.
        self.theta_ = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)
        return self

    def predict(self, X):
        return add_intercept(X) @ self.theta_


class LinearRegressionGD:
    """Zgjidhja iterative me gradient descent."""

    def __init__(self, learning_rate=0.1, n_iters=1000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def fit(self, X, y):
        Xb = add_intercept(X)
        n, p = Xb.shape
        self.theta_ = np.zeros(p)
        self.loss_history_ = []
        self.diverged_ = False

        for _ in range(self.n_iters):
            residuals = Xb @ self.theta_ - y
            loss = np.mean(residuals ** 2)
            if not np.isfinite(loss):          # learning rate shumë i madh
                self.diverged_ = True
                break
            self.loss_history_.append(loss)

            # Derivati i MSE sipas θ:  ∇MSE = (2/n) · Xᵀ(Xθ − y)
            gradient = (2 / n) * Xb.T @ residuals
            self.theta_ -= self.learning_rate * gradient
        return self

    def predict(self, X):
        return add_intercept(X) @ self.theta_


class StandardScaler:
    """Standardizon çdo kolonë: (x − mesatarja) / devijimi standard.
    Mesataret dhe devijimet llogariten VETËM nga të dhënat e trajnimit."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


def train_test_split(X, y, test_size=0.2, seed=42):
    """Ndan të dhënat rastësisht në trajnim dhe testim."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_size)
    test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]


# Metrikat e vlerësimit

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def r2(y_true, y_pred):
    """Pjesa e variancës së y që shpjegohet nga modeli."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot