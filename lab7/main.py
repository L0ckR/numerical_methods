"""ЛР 7, вариант 5. Эллиптическое уравнение с условиями Неймана и Робина."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
HEIGHT = np.pi/2
METHODS = ("Либмана", "Зейделя", "Верхняя релаксация")


def exact(x, y):
    return x*np.cos(y)


def solve(nx, ny, method, tolerance, max_iterations, omega):
    """Массив u[j,i] содержит значения в точках (x[i], y[j])."""
    if nx < 2 or ny < 2 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Нужны положительный допуск и хотя бы два интервала по каждой оси.")
    if method not in METHODS or not (0 < omega < 2):
        raise ValueError("Проверьте название метода и коэффициент релаксации 0 < ω < 2.")
    x = np.linspace(0, 1, nx+1)
    y = np.linspace(0, HEIGHT, ny+1)
    hx, hy = 1/nx, HEIGHT/ny
    ax, ay = 1/hx**2, 1/hy**2
    diagonal = np.full(nx+1, 2*ax + 2*ay - 1)
    diagonal[-1] -= 2/hx   # u_x(1,y) = u(1,y)
    left_flux = -2*np.cos(y[1:-1])/hx

    # Интерполируем значения с горизонтальных сторон как начальное приближение.
    u = (1-y[:,None]/HEIGHT)*x
    free = u[1:-1, :]
    j, i = np.ogrid[1:ny, :nx+1]
    red = (i+j) % 2 == 0
    black = ~red

    def neighbor_sum():
        rhs = ay*(u[2:, :] + u[:-2, :])
        rhs[:, 1:-1] += ax*(free[:, :-2] + free[:, 2:])
        # Исключение фиктивных узлов через центральную разность для u_x.
        rhs[:, 0] += 2*ax*free[:, 1] + left_flux
        rhs[:, -1] += 2*ax*free[:, -2]
        return rhs

    weight = omega if method == "Верхняя релаксация" else 1.0
    rhs = neighbor_sum()
    for iteration in range(1, max_iterations+1):
        if method == "Либмана":
            free[:] = rhs/diagonal
        else:
            # Чёрные узлы видят значения красных уже с текущей итерации.
            free[red] += weight*(rhs/diagonal-free)[red]
            free[black] += weight*(neighbor_sum()/diagonal-free)[black]
        rhs = neighbor_sum()
        residual = np.max(np.abs(rhs-diagonal*free))
        if residual <= tolerance:
            return x, y, u, iteration, residual
    raise RuntimeError(f"За {max_iterations} итераций невязка {residual:.3g} превышает допуск.")


def run():
    config = json.loads((HERE / "input.json").read_text(encoding="utf-8"))
    grids = config["refinement"]
    curves = {name: [] for name in METHODS}
    records, fields = [], {}
    for nx, ny in grids + config["other_grids"]:
        for name in METHODS:
            x, y, u, steps, residual = solve(
                nx, ny, name, config["tolerance"], config["max_iterations"], config["omega"]
            )
            error = np.max(np.abs(u-exact(x, y[:,None])))
            records.append((nx, ny, 1/nx, HEIGHT/ny, name, steps, residual, error))
            if [nx, ny] in grids:
                curves[name].append((HEIGHT/ny, error, steps))
            if [nx, ny] == grids[-1]:
                fields[name] = u
    with (HERE / "errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Nx", "Ny", "hx", "hy", "метод", "итерации", "max_residual", "max_error"])
        writer.writerows(records)
    nx, ny = grids[-1]
    x, y = np.linspace(0, 1, nx+1), np.linspace(0, HEIGHT, ny+1)
    X, Y = np.meshgrid(x, y)
    truth = exact(X,Y)
    with (HERE / "field.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["x", "y", "точное", *METHODS])
        writer.writerows(zip(X.flat, Y.flat, truth.flat, *(fields[m].flat for m in METHODS)))
    fig, axes = plt.subplots(1, 2, figsize=(8, 5), layout="constrained")
    u = fields["Верхняя релаксация"]
    for ax, data, title in zip(axes, (u, np.abs(u-truth)), ("Численное решение", "Абсолютная ошибка")):
        colors = ax.pcolormesh(x, y, data, shading="auto")
        ax.set(title=title, xlabel="x", ylabel="y", aspect="equal")
        fig.colorbar(colors, ax=ax, shrink=0.8)
    fig.savefig(HERE / "solution.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    # Все три итерационных метода сходятся к одной разностной функции.
    h, err, _ = zip(*curves["Верхняя релаксация"])
    axes[0].loglog(h, err, "o-", label="Верхняя релаксация")
    axes[0].loglog(h, np.asarray(h)**2 * err[-1]/h[-1]**2, "--", label="Порядок 2")
    axes[0].set(xlabel="Шаг по y", ylabel="Максимальная ошибка", title="Сходимость по сетке")
    for name in METHODS:
        h, _, steps = zip(*curves[name])
        axes[1].loglog(h, steps, "o-", label=name)
    axes[1].set(xlabel="Шаг по y", ylabel="Число итераций", title="До достижения допуска")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(HERE / "convergence.png", dpi=150)
    plt.close(fig)
    print(f"ЛР 7, вариант 5. Количество расчётов — {len(records)}.")


if __name__ == "__main__":
    run()
