"""
Лабораторная №5 — численное интегрирование.
Практикум Аристова–Лобанова–Завьялова, VII.9.5, варианты а)–д).

Для каждой из пяти табличных функций вычисляются:
- левые, средние и правые прямоугольники;
- составная формула трапеций;
- составная формула Симпсона;
- квадратуры Гаусса–Лежандра на 2, 3 и 4 узлах.

Важно: в таблицах заданы значения функции только в узлах. Внеузловые
значения, необходимые для средних прямоугольников и квадратур Гаусса,
получают кусочно-линейной интерполяцией. Для формул трапеций и Симпсона
используются непосредственно табличные значения в узлах.
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("lab5_all_variants")
OUT.mkdir(exist_ok=True)

DATA = {
    "а": (
        np.arange(0, 2.0001, 0.25),
        [1.000000, 0.989616, 0.958851, 0.908852, 0.841471, 0.759188, 0.664997, 0.562278, 0.454649],
    ),
    "б": (
        np.arange(0, 1.0001, 0.125),
        [0.000000, 0.021470, 0.293050, 0.494105, 0.541341, 0.516855, 0.468617, 0.416531, 0.367879],
    ),
    "в": (
        np.arange(0, 1.2001, 0.15),
        [1.000000, 1.007568, 1.031121, 1.073456, 1.140228, 1.242129, 1.400176, 1.660300, 2.143460],
    ),
    "г": (
        np.arange(0, 2.0001, 0.25),
        [1.000000, 0.979915, 0.927295, 0.858001, 0.785398, 0.716844, 0.655196, 0.600943, 0.553574],
    ),
    "д": (
        np.arange(0, 1.0001, 0.125),
        [0.000000, 0.124670, 0.247234, 0.364902, 0.473112, 0.563209, 0.616193, 0.579699, 0.000000],
    ),
}


def f_linear(xnodes: np.ndarray, ynodes: np.ndarray, z) -> np.ndarray:
    """Кусочно-линейная интерполяция по табличным узлам."""
    return np.interp(np.asarray(z, dtype=float), np.asarray(xnodes, dtype=float), np.asarray(ynodes, dtype=float))


def quadratures(xnodes: np.ndarray, ynodes: np.ndarray) -> list[tuple[str, float | None]]:
    """Вычисляет значения интеграла всеми заданными квадратурными формулами."""
    x = np.asarray(xnodes, dtype=float)
    y = np.asarray(ynodes, dtype=float)
    a, b = float(x[0]), float(x[-1])
    n = len(x) - 1
    h = (b - a) / n
    f = lambda z: f_linear(x, y, z)

    out: list[tuple[str, float | None]] = [
        ("Левые прямоугольники", float(h * np.sum(f(a + h * np.arange(n))))),
        ("Средние прямоугольники", float(h * np.sum(f(a + h * (np.arange(n) + 0.5))))),
        ("Правые прямоугольники", float(h * np.sum(f(a + h * np.arange(1, n + 1))))),
        ("Трапеции", float(h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1]))),
    ]

    if n % 2 == 0 and n >= 2:
        simp = float((h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2])))
        out.append(("Симпсон", simp))
    else:
        out.append(("Симпсон", None))

    for m in (2, 3, 4):
        z_leg, w_leg = np.polynomial.legendre.leggauss(m)
        q = 0.5 * (a + b) + 0.5 * (b - a) * z_leg
        val_g = float(0.5 * (b - a) * np.sum(w_leg * f(q)))
        out.append((f"Гаусс ({m} узла)", val_g))

    return out


def plot_variant_comparison(variant: str, xn: np.ndarray, yn: np.ndarray, results: list[tuple[str, float | None]]) -> None:
    """Строит двухпанельный график: геометрия/узлы интегрирования слева и сравнение оценок справа."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Левая панель: кусочно-линейная кривая, узлы таблицы и узлы Гаусса (4 узла)
    xx = np.linspace(xn[0], xn[-1], 400)
    ax_left.plot(xx, f_linear(xn, yn, xx), color="tab:blue", linewidth=2.0, label="Кусочно-линейная f(x)")
    ax_left.scatter(xn, yn, color="black", s=45, zorder=5, label="Табличные узлы")

    # Ступеньки левых и правых прямоугольников по исходным шагам для наглядности
    h = (xn[-1] - xn[0]) / (len(xn) - 1)
    x_left_edges = xn[0] + h * np.arange(len(xn) - 1)
    y_left_heights = f_linear(xn, yn, x_left_edges)
    for xl, yh in zip(x_left_edges, y_left_heights):
        ax_left.plot([xl, xl + h], [yh, yh], color="tab:orange", linestyle="--", linewidth=1.1, alpha=0.85)
        ax_left.plot([xl, xl], [0.0, yh], color="tab:orange", linestyle=":", linewidth=0.8, alpha=0.6)

    # Узлы Гаусса–Лежандра (m=4) на отрезке [a, b]
    z4, _ = np.polynomial.legendre.leggauss(4)
    q4 = 0.5 * (xn[0] + xn[-1]) + 0.5 * (xn[-1] - xn[0]) * z4
    ax_left.scatter(q4, f_linear(xn, yn, q4), marker="^", s=65, color="tab:red", zorder=6, label="Узлы Гаусса (m=4)")

    ax_left.set_xlabel("x")
    ax_left.set_ylabel("f(x)")
    ax_left.set_title(f"Вариант {variant}): функция, шаг h={h:g} и узлы")
    ax_left.grid(True, linestyle=":")
    ax_left.legend(loc="best", fontsize=8.5)

    # Правая панель: сравнение численных значений интеграла по методам
    valid = [(name, val) for name, val in results if val is not None]
    names = [name for name, _ in valid][::-1]
    vals = np.array([val for _, val in valid], dtype=float)[::-1]

    y_pos = np.arange(len(names))
    colors = [
        "tab:red" if "Гаусс" in n
        else "tab:green" if "Симпсон" in n
        else "tab:purple" if "Трапеции" in n
        else "tab:orange"
        for n in names
    ]

    bars = ax_right.barh(y_pos, vals, color=colors, alpha=0.85, height=0.62)
    v_min, v_max = float(np.min(vals)), float(np.max(vals))
    pad = max((v_max - v_min) * 0.25, 1e-4)
    ax_right.set_xlim(max(0.0, v_min - pad), v_max + pad * 1.4)

    for bar, v in zip(bars, vals):
        ax_right.text(v + pad * 0.08, bar.get_y() + bar.get_height() / 2.0, f"{v:.6f}",
                      va="center", ha="left", fontsize=8.5)

    ax_right.set_yticks(y_pos)
    ax_right.set_yticklabels(names, fontsize=8.5)
    ax_right.set_xlabel("Значение интеграла")
    ax_right.set_title(f"Вариант {variant}): разброс оценок (размах {v_max - v_min:.6f})")
    ax_right.grid(True, axis="x", linestyle=":")

    fig.suptitle(f"VII.9.5, вариант {variant}) — численное интегрирование", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / f"function_{variant}.png", dpi=170)
    plt.close(fig)


def main() -> None:
    rows = []
    print("VII.9.5 — варианты а)–д)")
    print("Внеузловые значения (средние прямоугольники, Гаусс): кусочно-линейная интерполяция.")
    print("Трапеции и Симпсон: по табличным узлам.")

    for v, (xn, yn) in DATA.items():
        h = float(xn[1] - xn[0])
        print(f"\nВариант {v}), интервал [{xn[0]:g}; {xn[-1]:g}], h={h:g}")
        res = quadratures(xn, yn)
        for name, val in res:
            formatted = f"{val:.8f}" if val is not None else "не рассчитано"
            print(f"  {name:26s}: {formatted}")
            rows.append([v, name, "" if val is None else f"{val:.8f}"])
        plot_variant_comparison(v, xn, yn, res)

    with (OUT / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Вариант", "Метод", "Интеграл"])
        w.writerows(rows)

    with (OUT / "source_tables.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Вариант", "x", "f(x)"])
        for v, (xn, yn) in DATA.items():
            w.writerows([[v, x, y] for x, y in zip(xn, yn)])

    print(f"\nГотово. Результаты и графики сохранены в: {OUT.resolve()}")


if __name__ == "__main__":
    main()