import sys
from pathlib import Path

from lab4_1_ivp import exact, solve
from ode import read_count

LAB_DIR = Path(__file__).resolve().parent
sys.path.append(str(LAB_DIR.parent))
from lab3.plotting import Series, save_plot


def plot_solutions(n, output_dir):
    nodes = [1 + i/n for i in range(n + 1)]
    curve = [(1 + i/400, exact(1 + i/400)) for i in range(401)]
    reference = Series("Точное решение", curve, "#293549")
    comparison = [reference]
    methods = [
        ("euler", "Эйлер", "#b45309"),
        ("rk4", "Рунге–Кутта", "#1559a3"),
        ("adams", "Адамс–Башфорт", "#08785b"),
    ]
    for method, name, color in methods:
        points = list(zip(nodes, solve(n, method)))
        error = max(abs(y - exact(x)) for x, y in points)
        label = f"{name}   ·   макс. |ошибка в узле| = {error:.3g}"
        samples = Series(label, points, color, markers=True)
        save_plot(output_dir / f"{method}.svg",
                  f"{name}   ·   задача Коши, h = {1/n:g}", [reference, samples])
        comparison.append(Series(label, points, color, markers=(method == "rk4"),
                                 dashed=(method == "adams")))
    save_plot(output_dir / "comparison.svg",
              f"Сравнение трёх методов   ·   задача Коши, h = {1/n:g}", comparison)


if __name__ == "__main__":
    plot_solutions(read_count(4), LAB_DIR / "graphs")
