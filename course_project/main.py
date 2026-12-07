"""Воспроизводимые эксперименты курсового проекта, тема 12."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

if __package__:
    from .solver import RADAU3, SDIRK2, adaptive, fixed_grid
else:
    from solver import RADAU3, SDIRK2, adaptive, fixed_grid


ROOT = Path(__file__).resolve().parent
METHODS = (SDIRK2, RADAU3)


def linear_system(rate):
    # Собственные векторы (1, 1) и (1, -1), коэффициенты при t=0 равны единице.
    matrix = 0.5 * np.array([[-1-rate, rate-1], [rate-1, -1-rate]])

    def exact(t):
        return np.stack((np.exp(-t) + np.exp(-rate*t), np.exp(-t) - np.exp(-rate*t)), axis=-1)

    return lambda t, y: matrix @ y, lambda t, y: matrix, exact


def kinetics(t, y):
    x, v, w = y
    first = -0.04*x + 1e4*v*w
    third = 3e7*v*v
    return np.array([first, -first-third, third])


def kinetics_jac(t, y):
    _, v, w = y
    return np.array([[-0.04, 1e4*w, 1e4*v],
                     [0.04, -1e4*w-6e7*v, -1e4*v],
                     [0, 6e7*v, 0]])


def write_table(name, columns, rows, out):
    with (out / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def run_experiments(out=ROOT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rhs, jac, exact = linear_system(4)
    convergence = []
    for method in METHODS:
        previous = None
        for n in (10, 20, 40, 80, 160):
            grid, solution = fixed_grid(method, rhs, jac, exact(0), (0, 1), n)
            error = np.max(abs(solution - exact(grid)))
            order = np.log2(previous/error) if previous is not None else None
            convergence.append((method.name, n, f"{error:.8e}", "" if order is None else f"{order:.4f}"))
            previous = error
    write_table("convergence.csv", ("method", "steps", "max_error", "order"), convergence, out)

    rhs, jac, exact = linear_system(1000)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), layout="constrained")
    dense = np.linspace(0, 0.12, 1000)
    axes[0].plot(dense, np.exp(-1000*dense), color="black", label="Точное решение")
    damping = []
    for method in METHODS:
        grid, solution = fixed_grid(method, rhs, jac, exact(0), (0, 1), 50)
        fast = (solution[:, 0] - solution[:, 1])/2
        axes[0].plot(grid[:7], fast[:7], "o--", ms=4, label=method.name)
        damping.append((method.name, f"{fast[1]:.8f}", f"{fast[2]:.8f}"))
    write_table("damping.csv", ("method", "fast_at_0.02", "fast_at_0.04"), damping, out)
    axes[0].set(xlabel="Время t", ylabel="Быстрая компонента", xlim=(-0.002, 0.12))
    axes[0].legend(fontsize=8)
    for method in METHODS:
        rows = [r for r in convergence if r[0] == method.name]
        axes[1].loglog([r[1] for r in rows], [float(r[2]) for r in rows], "o-", label=method.name)
    axes[1].set(xlabel="Число шагов на [0, 1]", ylabel="Максимальная ошибка")
    axes[1].legend()
    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)
    fig.savefig(out / "linear.png", dpi=165)
    plt.close(fig)

    initial = [1.0, 0.0, 0.0]
    timespan = (0, 100)
    reference = solve_ivp(kinetics, timespan, initial, method="Radau", jac=kinetics_jac,
                          rtol=2e-12, atol=[1e-14, 1e-17, 1e-14], dense_output=True)
    if not reference.success:
        raise RuntimeError(reference.message)
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), layout="constrained")
    for method in METHODS:
        for tol in (1e-3, 1e-5, 1e-7):
            run = adaptive(method, kinetics, kinetics_jac, initial, timespan, first_step=0.01,
                           rtol=tol, atol=tol*np.array([1e-2, 1e-5, 1e-2]))
            absolute = np.max(abs(run.values-reference.sol(run.time).T), axis=0)
            mass_error = np.max(abs(run.values.sum(axis=1)-1))
            summary.append((method.name, f"{tol:.0e}", len(run.time)-1, run.rejected,
                            *(f"{v:.5e}" for v in absolute), f"{mass_error:.2e}"))
            if tol == 1e-5:
                axes[1].loglog(run.time[1:], np.diff(run.time), ".-", label=method.name, ms=3, lw=0.8)
                if method is RADAU3:
                    for idx, label in enumerate(("y₁", "10⁴ y₂", "y₃")):
                        scale = 1e4 if idx == 1 else 1
                        axes[0].semilogx(run.time[1:], scale*run.values[1:, idx], label=label)
                    write_table("trajectory.csv", ("t", "y1", "y2", "y3"),
                                ([f"{v:.12e}" for v in row] for row in np.column_stack((run.time,run.values))), out)
    write_table("robertson.csv", ("method", "rtol", "accepted", "rejected", "error_y1",
                                  "error_y2", "error_y3", "mass_error"), summary, out)
    axes[0].set(xlabel="Время t", ylabel="Компоненты решения")
    axes[1].set(xlabel="Правый конец шага t", ylabel="Принятый шаг h")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.25)
    fig.savefig(out / "robertson.png", dpi=165)
    plt.close(fig)
    return convergence, summary


if __name__ == "__main__":
    convergence, summary = run_experiments()
    for method in METHODS:
        row = next(r for r in reversed(convergence) if r[0] == method.name)
        print(f"{method.name}: на {row[1]} шагах E = {row[2]}, порядок {row[3]}")
    for method, tol, steps, discarded, ex, ev, ew, mass in summary:
        print(f"{method}, rtol={tol}: шагов {steps}, отклонено {discarded}, "
              f"max|Δy₁|={ex}, max|Σyᵢ−1|={mass}")
