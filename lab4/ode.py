"""Численное интегрирование системы y' = z, z' = f(x, y, z)."""

import argparse
import math


def interval_count(step, minimum):
    if not math.isfinite(step) or step <= 0 or not math.isfinite(1 / step):
        raise ValueError("Шаг должен быть положительным конечным числом.")
    n = round(1 / step)
    if n < minimum or not math.isclose(n * step, 1, rel_tol=1e-12):
        raise ValueError(f"Шаг должен делить отрезок длины 1 минимум на {minimum} частей.")
    return n


def read_count(minimum):
    parser = argparse.ArgumentParser(description="Решение ОДУ для варианта 14")
    parser.add_argument("--step", type=float, default=0.1, help="шаг сетки (по умолчанию 0.1)")
    args = parser.parse_args()
    try:
        return interval_count(args.step, minimum)
    except ValueError as exc:
        parser.error(str(exc))


def rk4_step(f, x, y, z, h):
    k1, l1 = z, f(x, y, z)
    k2 = z + h * l1 / 2
    l2 = f(x + h / 2, y + h * k1 / 2, k2)
    k3 = z + h * l2 / 2
    l3 = f(x + h / 2, y + h * k2 / 2, k3)
    k4 = z + h * l3
    l4 = f(x + h, y + h * k3, k4)
    return (y + h * (k1 + 2*k2 + 2*k3 + k4) / 6,
            z + h * (l1 + 2*l2 + 2*l3 + l4) / 6)


def trajectory(f, a, b, initial, n, method):
    h = (b - a) / n
    states = [initial]
    slopes = []
    for i in range(n):
        x = a + i * h
        y, z = states[-1]
        if method == "euler":
            next_state = y + h*z, z + h*f(x, y, z)
        elif method == "rk4":
            next_state = rk4_step(f, x, y, z, h)
        elif method == "adams":
            slopes.append((z, f(x, y, z)))
            if i < 3:
                next_state = rk4_step(f, x, y, z, h)
            else:
                dy, dz = (55*v0 - 59*v1 + 37*v2 - 9*v3
                          for v0, v1, v2, v3 in zip(*slopes[-4:][::-1]))
                next_state = y + h*dy/24, z + h*dz/24
        else:
            raise ValueError(f"Неизвестный метод: {method}")
        states.append(next_state)
    return states


def report(name, order, a, b, coarse, fine, exact):
    n = len(coarse) - 1
    print(f"\n{name}, p = {order}, h = {(b-a)/n:g}")
    print("       x          y(h)        y(h/2)         точно     |ошибка h|   |ошибка h/2|   Рунге–Ромберг(h/2)")
    for i, yh in enumerate(coarse):
        x = a + (b - a)*i/n
        yf = fine[2*i]
        target = exact(x)
        estimate = abs(yf - yh) / (2**order - 1)
        print(f"{x:8.4f} {yh:13.9f} {yf:13.9f} {target:13.9f} "
              f"{abs(yh-target):14.6e} {abs(yf-target):14.6e} {estimate:20.6e}")
