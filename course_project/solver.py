"""Неявные методы Рунге–Кутты для систем y' = f(t, y) с заданным якобианом."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Method:
    name: str
    order: int
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray


gamma = 1 - 1 / np.sqrt(2)
SDIRK2 = Method("SDIRK2", 2, np.array([[gamma, 0], [1 - gamma, gamma]]),
                np.array([1 - gamma, gamma]), np.array([gamma, 1.0]))
RADAU3 = Method("Radau IIA", 3, np.array([[5/12, -1/12], [3/4, 1/4]]),
                np.array([3/4, 1/4]), np.array([1/3, 1.0]))


class StageFailure(ArithmeticError):
    """Уравнения стадий не удалось решить с выбранным шагом."""


def rk_step(method, rhs, jac, time, state, h):
    """Один шаг полным методом Ньютона. Оба метода обладают stiff accuracy."""
    stage_times = time + h * method.c
    stages = np.tile(state, (len(method.c), 1))
    block_identity = np.eye(stages.size)
    for iteration in range(13):
        values = np.array([rhs(t, y) for t, y in zip(stage_times, stages)])
        residual = stages - state - h * (method.a @ values)
        # Покомпонентное масштабирование особенно важно на задаче Робертсона.
        scale = np.maximum(1.0, np.maximum(abs(stages), abs(state)))
        if np.max(abs(residual) / scale) <= 32 * np.finfo(float).eps:
            return stages[-1].copy(), iteration
        if iteration == 12 or not np.all(np.isfinite(residual)):
            break
        jacobians = [jac(t, y) for t, y in zip(stage_times, stages)]
        blocks = np.block([[a * block for a, block in zip(row, jacobians)]
                           for row in method.a])
        try:
            correction = np.linalg.solve(block_identity - h * blocks, residual.ravel())
        except np.linalg.LinAlgError as error:
            raise StageFailure("Вырожденная матрица Ньютона") from error
        stages -= correction.reshape(stages.shape)
    raise StageFailure("Метод Ньютона не сошёлся за 12 итераций")


def fixed_grid(method, rhs, jac, y0, t_span, n):
    """Возвращает узлы сетки и состояния в этих узлах."""
    t0, end = t_span
    if n < 1 or end <= t0:
        raise ValueError("Нужны положительное число шагов и возрастающий интервал")
    grid = np.linspace(t0, end, n + 1)
    states = np.empty((n + 1, len(y0)))
    states[0] = y0
    for i, h in enumerate(np.diff(grid)):
        states[i + 1], _ = rk_step(method, rhs, jac, grid[i], states[i], h)
    return grid, states


@dataclass
class AdaptiveResult:
    time: np.ndarray
    values: np.ndarray
    rejected: int


def adaptive(method, rhs, jac, y0, t_span, first_step, rtol, atol):
    """Контроль локальной ошибки удвоением числа шагов. Сохраняет уточнённый слой."""
    time, end = map(float, t_span)
    state = np.array(y0, dtype=float)
    atol = np.broadcast_to(np.array(atol, dtype=float), state.shape)
    if not (end > time and first_step > 0 and rtol > 0 and np.all(atol > 0)):
        raise ValueError("Проверьте интервал, начальный шаг и допуски")
    h = float(first_step)
    times, values = [time], [state]
    rejected = 0
    while time < end:
        h = min(h, end - time)
        if time + 0.5 * h == time:
            raise ArithmeticError("Шаг меньше разрешения арифметики")
        try:
            full, _ = rk_step(method, rhs, jac, time, state, h)
            half, _ = rk_step(method, rhs, jac, time, state, h / 2)
            fine, _ = rk_step(method, rhs, jac, time + h / 2, half, h / 2)
            tolerance = atol + rtol * np.maximum(abs(fine), abs(state))
            error = np.max(abs(fine - full) / ((2**method.order - 1) * tolerance))
        except StageFailure:
            h *= 0.5
            rejected += 1
            continue
        if error <= 1:
            time = end if h == end - time else time + h
            state = fine
            times.append(time)
            values.append(state)
        else:
            rejected += 1
        factor = 4.0 if error == 0 else np.clip(0.9 * error ** (-1/(method.order + 1)), 0.2, 4)
        h *= factor
    return AdaptiveResult(np.array(times), np.array(values), rejected)
