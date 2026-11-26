"""4.1. Задача Коши для варианта 14."""

from math import cos, sin, tan

from ode import read_count, report, trajectory


def acceleration(x, y, z):
    return -2*z/tan(x) - 3*y


def exact(x):
    # u = y sin(x), u'' + 4u = 0. Начальные данные задаются в точке 1.
    t = 2*(x - 1)
    return (sin(1)*cos(t) + (sin(1) + cos(1))*sin(t)/2) / sin(x)


def solve(n, method):
    states = trajectory(acceleration, 1, 2, (1, 1), n, method)
    return [y for y, z in states]


if __name__ == "__main__":
    n = read_count(4)
    for method, name, order in [("euler", "Эйлер", 1), ("rk4", "Рунге–Кутта", 4),
                                ("adams", "Адамс–Башфорт", 4)]:
        report(name, order, 1, 2, solve(n, method), solve(2*n, method), exact)
