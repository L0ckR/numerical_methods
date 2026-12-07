"""Лабораторная работа 6. Волновое уравнение, вариант 45."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu


LEFT, RIGHT = -1.5 * np.pi, 1.5 * np.pi
LABELS = {"explicit": "Явная", "implicit": "Неявная"}


def exact(t, x):
    amplitude = 2 * np.cos(2 * t) + 2 / 3 * np.cos(t)
    return 4 * t * x**2 + 3 * x - 4 / 3 * t**2 + amplitude * np.sin(2 * x)


def source(t, x):
    return 2 * np.sin(2 * x) * np.cos(t) - 8 * t - 8 / 3


def boundary(t):
    common = 3 - 4 * np.cos(2 * t) - 4 / 3 * np.cos(t)
    return common - 12 * np.pi * t, common + 12 * np.pi * t


def set_endpoints(u, h, t):
    left, right = boundary(t)
    u[0] = (4 * u[1] - u[2] - 2 * h * left) / 3
    u[-1] = (4 * u[-2] - u[-3] + 2 * h * right) / 3


def solve(scheme="explicit", nx=120, nt=20):
    """Вернуть x, t и значения u[n, j]. nx и nt — количества интервалов."""
    if scheme not in LABELS:
        raise ValueError("Схема должна быть explicit или implicit.")
    if nx < 3 or nt < 2:
        raise ValueError("Требуется не менее 3 интервалов по x и 2 по t.")

    x = np.linspace(LEFT, RIGHT, nx + 1)
    t = np.linspace(0, 1, nt + 1)
    h, tau = (RIGHT - LEFT) / nx, 1 / nt
    r = (tau / h) ** 2
    if scheme == "explicit" and r > 1:
        raise ValueError("Явной схеме требуется τ/h ≤ 1. Увеличьте --nt.")

    u = np.empty((nt + 1, nx + 1))
    u[0] = 3 * x + 8 / 3 * np.sin(2 * x)
    acceleration = -32 / 3 * np.sin(2 * x) + source(0, x)
    u[1] = u[0] + tau * 4 * x**2 + tau**2 / 2 * acceleration
    set_endpoints(u[1], h, t[1])

    if scheme == "implicit":
        matrix = diags([-r, 1 + 2 * r, -r], [-1, 0, 1],
                       shape=(nx + 1, nx + 1), format="lil")
        matrix[0, :3] = [-3, 4, -1]
        matrix[-1, -3:] = [1, -4, 3]
        factor = splu(matrix.tocsc())

    for n in range(1, nt):
        rhs = 2 * u[n] - u[n - 1] + tau**2 * source(t[n], x)
        if scheme == "explicit":
            u[n + 1, 1:-1] = rhs[1:-1] + r * np.diff(u[n], n=2)
            set_endpoints(u[n + 1], h, t[n + 1])
        else:
            left, right = boundary(t[n + 1])
            rhs[0], rhs[-1] = 2 * h * left, 2 * h * right
            u[n + 1] = factor.solve(rhs)
    return x, t, u


def max_error(x, t, u):
    return np.max(np.abs(u - exact(t[:, None], x)))


def convergence(scheme, nx=120, nt=20, levels=3):
    """Строки (nx, nt, максимальная ошибка, наблюдаемый порядок)."""
    if levels < 1:
        raise ValueError("Число сеток должно быть положительным.")
    rows = []
    for _ in range(levels):
        error = max_error(*solve(scheme, nx, nt))
        order = np.log2(rows[-1][2] / error) if rows else np.nan
        rows.append((nx, nt, error, order))
        nx, nt = 2 * nx, 2 * nt
    return rows


def make_figure(x, t, solutions):
    """Профили на последнем слое и пространственная норма ошибки по времени."""
    fig, (profiles, errors) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    reference = exact(t[:, None], x)
    profiles.plot(x, reference[-1], color="black", label="Точное решение")
    for scheme, u in solutions.items():
        profiles.plot(x, u[-1], linestyle="none", marker="o" if scheme == "explicit" else "x",
                      fillstyle="none", markevery=max(1, len(x) // 18), label=LABELS[scheme])
        errors.plot(t, np.max(np.abs(u - reference), axis=1), label=LABELS[scheme])
    profiles.set(xlabel="x", ylabel="u(1, x)", title="Решение при t = 1")
    errors.set(xlabel="t", ylabel="Максимальная ошибка по x", title="Абсолютная погрешность")
    for axis in (profiles, errors):
        axis.grid(alpha=0.25)
        axis.legend()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=120, help="число интервалов по x")
    parser.add_argument("--nt", type=int, default=20, help="число интервалов по t")
    parser.add_argument("--levels", type=int, default=3, help="число сеток для проверки сходимости")
    parser.add_argument("--scheme", choices=["both", *LABELS], default="both")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    schemes = list(LABELS) if args.scheme == "both" else [args.scheme]
    solutions = {}
    summary = ["Вариант 45. Ошибка E = max по всем пространственно-временным узлам.",
               "Схема      Nx     Nt              E       log2(E₁/E₂)"]
    try:
        for scheme in schemes:
            x, t, solutions[scheme] = solve(scheme, args.nx, args.nt)
            for nx, nt, error, order in convergence(scheme, args.nx, args.nt, args.levels):
                order_text = f"{order:.4f}" if np.isfinite(order) else "—"
                summary.append(f"{LABELS[scheme]:8} {nx:5d}  {nt:5d}  {error:13.6e}  {order_text:>10}")
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    print("\n".join(summary))
    header = "\n".join([*summary, "Последний слой, t = 1",
                        "x   Точное решение   " + "   ".join(LABELS[s] for s in schemes)])
    profiles = np.column_stack([x, exact(t[-1], x), *(u[-1] for u in solutions.values())])
    np.savetxt(args.out / "output.txt", profiles, fmt="%.9f", header=header, encoding="utf-8")
    fig = make_figure(x, t, solutions)
    fig.savefig(args.out / "solution.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
