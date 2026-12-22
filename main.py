"""
Trajnon dhe krahason tre modele regresioni linear mbi California Housing:
ekuacionet normale, gradient descent (të dyja nga zeroja) dhe scikit-learn.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression

from linear_regression import (LinearRegressionGD, LinearRegressionNormal, StandardScaler,
                               mae, mse, r2, rmse, train_test_split)


def evaluate(name, y_true, y_pred, seconds):
    print(f"{name:<22} RMSE = {rmse(y_true, y_pred):.4f}   MAE = {mae(y_true, y_pred):.4f}   "
          f"R² = {r2(y_true, y_pred):.4f}   koha = {seconds * 1000:.1f} ms")


def timed_fit(model, X, y):
    start = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - start


def plot_learning_rates(X, y, best_mse, path):
    """Si ndikon learning rate te konvergjenca e gradient descent."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lr in [0.01, 0.1, 0.5]:
        model = LinearRegressionGD(learning_rate=lr, n_iters=500).fit(X, y)
            diverged = model.diverged_ or model.loss_history_[-1] > model.loss_history_[0]
        label = f"α = {lr}" + ("  (divergjon)" if diverged else "")
        ax.plot(model.loss_history_, label=label)
    ax.axhline(best_mse, color="black", linestyle="--", linewidth=1, label="Minimumi (ekuacionet normale)")
    ax.set_yscale("log")
    ax.set_xlabel("Iteracioni")
    ax.set_ylabel("MSE e trajnimit (shkallë log)")
    ax.set_title("Gradient descent me learning rate të ndryshëm")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_predictions(y_true, y_pred, path):
    """Vlerat e parashikuara kundrejt atyre të vërteta (set-i i testimit)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=4, alpha=0.3)
    lims = [0, max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, color="red", linewidth=1, label="Parashikim i përsosur")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Vlera e vërtetë (100,000 $)")
    ax.set_ylabel("Vlera e parashikuar (100,000 $)")
    ax.set_title(f"Parashikimet në set-in e testimit (R² = {r2(y_true, y_pred):.3f})")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_coefficients(theta, feature_names, path):
    """Koeficientët e standardizuar: sa ndikon secili tregues te çmimi."""
    coefs = theta[1:]                      # pa intercept-in
    order = np.argsort(coefs)
    colors = ["tab:red" if c < 0 else "tab:blue" for c in coefs[order]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(np.array(feature_names)[order], coefs[order], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Koeficienti (për 1 devijim standard ndryshim)")
    ax.set_title("Ndikimi i çdo treguesi te vlera e banesës")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("images", exist_ok=True)

    # 1. Të dhënat
    data = fetch_california_housing()
    X, y, names = data.data, data.target, data.feature_names
    print(f"Të dhënat: {X.shape[0]:,} rreshta, {X.shape[1]} tregues: {', '.join(names)}\n")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)

    # 2. Standardizimi (i domosdoshëm për gradient descent)
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    # 3. Trajnimi i tre modeleve
    normal = LinearRegressionNormal()
    gd = LinearRegressionGD(learning_rate=0.1, n_iters=1000)
    sk = LinearRegression()

    t_normal = timed_fit(normal, X_train_s, y_train)
    t_gd = timed_fit(gd, X_train_s, y_train)
    t_sk = timed_fit(sk, X_train_s, y_train)
    theta_sk = np.concatenate([[sk.intercept_], sk.coef_])

    # 4. Vlerësimi në set-in e testimit
    print("Rezultatet në set-in e testimit:")
    evaluate("Ekuacionet normale", y_test, normal.predict(X_test_s), t_normal)
    evaluate("Gradient descent", y_test, gd.predict(X_test_s), t_gd)
    evaluate("scikit-learn", y_test, sk.predict(X_test_s), t_sk)

    # 5. A përputhen koeficientët?
    print("\nDiferenca maksimale e koeficientëve:")
    print(f"  Ekuacionet normale vs scikit-learn: {np.max(np.abs(normal.theta_ - theta_sk)):.2e}")
    print(f"  Gradient descent   vs scikit-learn: {np.max(np.abs(gd.theta_ - theta_sk)):.2e}")

    print("\nKoeficientët (ekuacionet normale, tregues të standardizuar):")
    print(f"  {'Intercept':<12} {normal.theta_[0]:+.4f}")
    for name, coef in zip(names, normal.theta_[1:]):
        print(f"  {name:<12} {coef:+.4f}")

    # 6. Grafikët
    best_mse = mse(y_train, normal.predict(X_train_s))
    plot_learning_rates(X_train_s, y_train, best_mse, "images/learning_rates.png")
    plot_predictions(y_test, normal.predict(X_test_s), "images/predictions.png")
    plot_coefficients(normal.theta_, names, "images/coefficients.png")
    print("\nGrafikët u ruajtën në dosjen images/")