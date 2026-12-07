"""ЛР 5, вариант 5. Уравнение теплопроводности на [0,1]."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SCHEMES = {"Явная": 0.0, "Неявная": 1.0, "Кранка–Николсона": 0.5}


def exact(x, t):
    return -np.expm1(-np.pi**2*t)*np.sin(np.pi*x)/np.pi**2


def factor_tridiagonal(size, r):
    """Факторизация симметричной матрицы с диагоналями −r, 1+2r, −r."""
    pivots = np.full(size, 1+2*r)
    multipliers = np.empty(size-1)
    for i in range(size-1):
        multipliers[i] = -r/pivots[i]
        pivots[i+1] += r*multipliers[i]
    return pivots, multipliers


def backsolve(rhs, pivots, multipliers, r):
    """Прямой и обратный ход для уже факторизованной матрицы."""
    for i, multiplier in enumerate(multipliers):
        rhs[i+1] -= multiplier*rhs[i]
    rhs[-1] /= pivots[-1]
    for i in range(len(rhs)-2, -1, -1):
        rhs[i] = (rhs[i]+r*rhs[i+1])/pivots[i]
    return rhs


def solve(nx, nt, end_time, samples, theta):
    if nx < 2 or nt < 1 or end_time <= 0 or not 0 <= theta <= 1:
        raise ValueError("Проверьте размер сетки, конечное время и вес схемы.")
    x = np.linspace(0, 1, nx+1)
    tau = end_time/nt
    r = tau*nx**2
    if theta == 0 and r > 0.5 + 1e-12:
        raise ValueError("Для явной схемы необходимо τ/h² ≤ 1/2.")
    sample_steps = {}
    for t in samples:
        k = round(t/tau)
        if not (0 <= k <= nt and np.isclose(k*tau, t)):
            raise ValueError(f"Момент t={t} отсутствует среди слоёв сетки.")
        sample_steps[k] = t

    u = np.zeros(nx+1)
    forcing = tau*np.sin(np.pi*x[1:-1])
    if theta:
        pivots, multipliers = factor_tridiagonal(nx-1, theta*r)
    profiles = {sample_steps[0]: u.copy()} if 0 in sample_steps else {}
    for k in range(1, nt+1):
        rhs = u[1:-1]+forcing
        if theta != 1:
            rhs += (1-theta)*r*(u[2:]-2*u[1:-1]+u[:-2])
        if theta:
            rhs = backsolve(rhs, pivots, multipliers, theta*r)
        u[1:-1] = rhs
        if k in sample_steps:
            profiles[sample_steps[k]] = u.copy()
    return x, profiles


def run():
    config = json.loads((HERE / "input.json").read_text(encoding="utf-8"))
    end_time, times = config["end_time"], config["samples"]
    grids = config["refinement"]
    curves = {name: [] for name in SCHEMES}
    profiles = {}
    records = []
    for nx, nt in grids + config["other_grids"]:
        for name, theta in SCHEMES.items():
            x, data = solve(nx, nt, end_time, times, theta)
            for t, values in data.items():
                error = np.max(np.abs(values-exact(x, t)))
                records.append((nx, nt, 1/nx, end_time/nt, t, name, error))
                if t == times[-1] and [nx, nt] in grids:
                    curves[name].append((1/nx, error))
                if [nx, nt] == grids[-1]:
                    profiles[name, t] = values
    with (HERE / "errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Nx", "Nt", "h", "tau", "t", "схема", "max_error"])
        writer.writerows(records)

    x = np.linspace(0, 1, grids[-1][0]+1)
    with (HERE / "profiles.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["t", "x", "точное", *SCHEMES])
        for t in times:
            writer.writerows(zip(np.full_like(x, t), x, exact(x, t), *(profiles[s,t] for s in SCHEMES)))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for t in times:
        line, = axes[0].plot(x, exact(x, t), label=f"t = {t:g}")
        axes[0].plot(x[::5], profiles["Кранка–Николсона",t][::5], ".", color=line.get_color())
    axes[0].set(title="Точное решение и узлы Кранка–Николсона", ylabel="u(x,t)")
    for name in SCHEMES:
        values = profiles[name, times[-1]]
        axes[1].plot(x, np.abs(values-exact(x,times[-1])), label=name)
    axes[1].set(title=f"Ошибка при t = {times[-1]:g}", ylabel="|u − U|")
    for ax in axes:
        ax.set_xlabel("x")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.savefig(HERE / "solution.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for name, data in curves.items():
        h, error = zip(*data)
        ax.loglog(h, error, "o-", label=name)
    ax.set(title=f"Сходимость при t = {times[-1]:g}", xlabel="Шаг по пространству h", ylabel="Максимальная ошибка")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.savefig(HERE / "convergence.png", dpi=150)
    plt.close(fig)
    print(f"ЛР 5, вариант 5. Строк в таблице погрешностей — {len(records)}.")


if __name__ == "__main__":
    run()
