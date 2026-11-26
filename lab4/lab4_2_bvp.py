"""4.2. Краевая задача для варианта 14."""

import sys
from math import exp, expm1
from pathlib import Path

from ode import read_count, report, trajectory

# Прогонка из лабораторной 1.2.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab1"))
from lab2_thomas import thomas


def acceleration(x, y, z):
    e = exp(x)
    return (e*y + 2*z) / (e + 1)


def shooting(n):
    # При заданном y'(0)=1 начальное значение y(0)=s свободно.
    def shoot(s):
        return trajectory(acceleration, 0, 1, (s, 1), n, "rk4")

    def residual(states):
        y, z = states[-1]
        return z - y - 1

    r0, r1 = residual(shoot(0)), residual(shoot(1))
    # Для линейной задачи невязка аффинна по s.
    s = -r0 / (r1 - r0)
    return [y for y, z in shoot(s)]


def finite_difference(n):
    h = 1 / n
    lower, diagonal, upper, rhs = [], [], [], []
    # y(h) = y(0) + h z(0) + h² f(0,y(0),z(0))/2 + O(h³).
    diagonal.append(-(1 + h*h/4))
    upper.append(1)
    rhs.append(h + h*h/2)
    for i in range(1, n):
        e = exp(i*h)
        lower.append(1 + h/(e + 1))
        diagonal.append(-2 - h*h*e/(e + 1))
        upper.append(1 - h/(e + 1))
        rhs.append(0)
    # y(1-h) = y(1) - h z(1) + h² f(1,y(1),z(1))/2 + O(h³),
    # где z(1) = y(1) + 1.
    e = exp(1)
    lower.append(1)
    diagonal.append(-(1 - h + h*h*(e + 2)/(2*(e + 1))))
    rhs.append(-h + h*h/(e + 1))
    solution, _, _ = thomas(lower, diagonal, upper, rhs)
    return solution


if __name__ == "__main__":
    n = read_count(2)
    for method, name, order in [(shooting, "Стрельба (Рунге–Кутта)", 4),
                                (finite_difference, "Конечные разности", 2)]:
        report(name, order, 0, 1, method(n), method(2*n), expm1)
