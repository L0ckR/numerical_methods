"""Двумерная теплопроводность, вариант 5. Массив решения имеет оси (t, x, y)."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu


X_END, Y_END = np.pi / 2, np.log(2)
NAMES = {"adi": "Переменные направления", "fractional": "Дробные шаги"}
HERE = Path(__file__).resolve().parent


def exact(x, y, t, a=1.0):
    return np.cos(2 * x) * np.sinh(y) * np.exp(-3 * a * t)


def laplacian(size, coefficient):
    return diags([coefficient, -2 * coefficient, coefficient], [-1, 0, 1],
                 shape=(size, size), format="csc")


def solve(method="adi", nx=32, ny=24, nt=64, a=1.0, final_time=0.5):
    """Два одномерных решения на слой. nx, ny и nt — количества интервалов."""
    if method not in NAMES:
        raise ValueError(f"Неизвестный метод {method}")
    if not all(isinstance(n, int) for n in (nx, ny, nt)) or min(nx, ny) < 3 or nt < 1:
        raise ValueError("Нужны целые nx, ny ≥ 3 и nt ≥ 1.")
    if not np.all(np.isfinite([a, final_time])) or min(a, final_time) <= 0:
        raise ValueError("a и конечное время должны быть положительными и конечными.")

    x = np.linspace(0, X_END, nx + 1)
    y = np.linspace(0, Y_END, ny + 1)
    t = np.linspace(0, final_time, nt + 1)
    hx, hy, tau = x[1], y[1], t[1]
    cx, cy = a / hx**2, a / hy**2
    ax = laplacian(nx - 1, cx)
    ay = laplacian(ny - 1, cy)
    # Исключаем нижний узел по (-3u₀+4u₁-u₂)/(2hᵧ)=g.
    ay[0, 0], ay[0, 1] = -2 * cy / 3, 2 * cy / 3
    x_data = np.zeros((nx - 1, ny - 1))
    x_data[0] = cx * np.sinh(y[1:-1])
    x_data[-1] = -x_data[0]
    cos_x = np.cos(2 * x[1:-1])
    y_data = np.zeros_like(x_data)
    y_data[:, 0] = -2 * hy * cy * cos_x / 3
    y_data[:, -1] = 0.75 * cy * cos_x

    step = tau / 2 if method == "adi" else tau
    solve_x = splu(eye(nx - 1, format="csc") - step * ax).solve
    solve_y = splu(eye(ny - 1, format="csc") - step * ay).solve
    u = np.empty((nt + 1, nx + 1, ny + 1))
    u[0] = np.cos(2 * x[:, None]) * np.sinh(y)
    for n in range(nt):
        current = u[n, 1:-1, 1:-1]
        decay = np.exp(-3 * a * t[n + 1])
        if method == "adi":
            # Исключение Aₓu* из двух стадий даёт согласованное краевое
            # значение u* на вертикальных сторонах. Здесь u_yy = u на них.
            previous_decay = np.exp(-3 * a * t[n])
            half_decay = (previous_decay + decay) / 2 + tau * a * (previous_decay - decay) / 4
            x_half = half_decay * x_data
            half = solve_x(current + step * ((ay @ current.T).T + previous_decay * y_data + x_half))
            interior = solve_y((half + step * (ax @ half + x_half + decay * y_data)).T).T
        else:
            half = solve_x(current + tau * decay * x_data)
            interior = solve_y((half + tau * decay * y_data).T).T
        layer = u[n + 1]
        layer[1:-1, 1:-1] = interior
        layer[1:-1, -1] = 0.75 * cos_x * decay
        layer[1:-1, 0] = (4 * interior[:, 0] - interior[:, 1] - 2 * hy * cos_x * decay) / 3
        layer[0] = np.sinh(y) * decay
        layer[-1] = -layer[0]
    return x, y, t, u


def time_errors(x, y, t, u, a):
    return np.abs(u - exact(x[None, :, None], y, t[:, None, None], a)).max(axis=(1, 2))


def run(config, out):
    out.mkdir(parents=True, exist_ok=True)
    records, slices, final_fields = [], [], {}
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), layout="constrained")
    for col, (method, name) in enumerate(NAMES.items()):
        x, y, t, u = solve(method, **config)
        final_fields[method] = u[-1].copy()
        errors = time_errors(x, y, t, u, config["a"])
        field = axes[0, col].pcolormesh(x, y, u[-1].T, shading="auto", cmap="coolwarm")
        fig.colorbar(field, ax=axes[0, col], label="u")
        axes[0, col].set(xlabel="x", ylabel="y", title=name + f", t = {t[-1]:g}")
        axes[1, 0].plot(t, errors, label=name)
        for k in sorted({len(t) // 4, len(t) // 2, len(t) - 1}):
            slices.append((method, t[k], errors[k]))

        for experiment in ("x", "y", "time", "joint"):
            for factor in (1, 2, 4):
                nx, ny, nt = (config[key] for key in ("nx", "ny", "nt"))
                if experiment in ("x", "joint"):
                    nx *= factor
                if experiment in ("y", "joint"):
                    ny *= factor
                if experiment in ("time", "joint"):
                    nt *= factor
                if (nx, ny, nt) == (len(x) - 1, len(y) - 1, len(t) - 1):
                    err = errors[-1]
                else:
                    xx, yy, tt, vv = solve(method, nx, ny, nt, config["a"], config["final_time"])
                    err = np.abs(vv[-1] - exact(xx[:, None], yy, tt[-1], config["a"])).max()
                records.append((method, experiment, nx, ny, nt, err))
        joint = [r for r in records if r[:2] == (method, "joint")]
        axes[1, 1].loglog([r[2] for r in joint], [r[-1] for r in joint], "o-", label=name)
    axes[1, 0].set(xlabel="t", ylabel="Максимальная ошибка по x и y")
    axes[1, 1].set(xlabel="Число интервалов по x", ylabel="Ошибка при конечном t")
    for ax in axes[1]:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.savefig(out / "solution.png", dpi=150)
    plt.close(fig)
    for filename, header, rows in (
        ("errors.csv", ("method", "experiment", "nx", "ny", "nt", "final_max_error"), records),
        ("layers.csv", ("method", "time", "max_error"), slices),
    ):
        with (out / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    field = np.column_stack((xx.ravel(), yy.ravel(), exact(xx, yy, t[-1], config["a"]).ravel(),
                             final_fields["adi"].ravel(), final_fields["fractional"].ravel()))
    np.savetxt(out / "field.csv", field, delimiter=",", fmt="%.10g",
               header="x,y,exact,adi,fractional", comments="")
    for method, time, error in slices:
        print(f"{NAMES[method]:24} t={time:.4f}  E={error:.6e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input.json")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    run(json.loads(args.input.read_text(encoding="utf-8")), args.out)
