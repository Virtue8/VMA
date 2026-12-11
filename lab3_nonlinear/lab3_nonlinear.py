"""
Вычислительная математика — лабораторная №3.
Практикум Аристова — Лобанова — Завьялова.

Выбранные задачи:
  IV.12.3, а): 2*x**2 + 5*x - 3 = 0;
  IV.12.3, д): arctan(x - 1) + 2*x = 0;
  IV.12.4, г):
      sin(x + 2) - y = 1.5,
      x + cos(y - 2) = 0.5;
  IV.12.6, б):
      (x - 1.4)**2 - (y - 0.6)**2 = 1,
      4.2*x**2 + 8.8*y**2 = 1.42.

Методы:
  - деление отрезка пополам;
  - простая итерация;
  - метод Ньютона для скалярных уравнений;
  - метод Ньютона для систем;
  - простая итерация для систем (фиксированная матрица предобуславливания).

Точность вычислений строже требований задач, чтобы продемонстрировать запас.
Зависимости: numpy, matplotlib.
Установка: python -m pip install numpy matplotlib
Запуск: python lab3_nonlinear.py
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("results_lab3")
OUT.mkdir(exist_ok=True)

EPS = 1e-10
MAX_ITER = 500


# ---------------------------------------------------------------------
# Скалярные уравнения IV.12.3
# ---------------------------------------------------------------------

SCALAR_TASKS = {
    "IV.12.3 а) 2x² + 5x - 3 = 0": {
        "f": lambda x: 2*x*x + 5*x - 3,
        "df": lambda x: 4*x + 5,
        "brackets": [(-4.0, -2.0), (0.0, 1.0)],
        "plot_range": (-4.5, 1.5),
    },
    "IV.12.3 д) arctg(x-1) + 2x = 0": {
        "f": lambda x: np.arctan(x - 1.0) + 2.0*x,
        "df": lambda x: 1.0/(1.0 + (x - 1.0)**2) + 2.0,
        "brackets": [(0.0, 1.0)],
        "plot_range": (-0.5, 1.2),
    },
}


def bisection(f, a, b, eps=EPS):
    """Метод половинного деления. Требует f(a)*f(b) < 0."""
    fa, fb = f(a), f(b)
    if fa == 0:
        return a, [a], True
    if fb == 0:
        return b, [b], True
    if fa * fb > 0:
        raise ValueError(f"На [{a}, {b}] нет смены знака функции.")

    history = []
    for _ in range(MAX_ITER):
        c = (a + b) / 2.0
        fc = f(c)
        history.append(c)

        if abs(fc) <= eps or (b - a)/2.0 <= eps:
            return c, history, True

        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    return (a+b)/2.0, history, False


def scalar_newton(f, df, x0, eps=EPS):
    """Классический метод Ньютона для одного уравнения."""
    x = float(x0)
    history = [x]

    for _ in range(MAX_ITER):
        derivative = df(x)
        if abs(derivative) < 1e-14:
            return x, history, False

        x_new = x - f(x)/derivative
        history.append(x_new)

        if abs(x_new - x) <= eps and abs(f(x_new)) <= eps:
            return x_new, history, True
        x = x_new

    return x, history, abs(f(x)) <= eps


def scalar_fixed_point(f, df, a, b, eps=EPS):
    """
    Простая итерация x_(k+1)=phi(x_k), phi(x)=x-lambda*f(x).
    lambda выбирается по производной в середине интервала локализации.
    """
    midpoint = (a+b)/2.0
    derivative = df(midpoint)
    if abs(derivative) < 1e-14:
        raise ValueError("Нельзя построить итерацию: производная близка к нулю.")

    lam = 1.0/derivative
    phi = lambda x: x - lam*f(x)
    x = midpoint
    history = [x]

    for _ in range(MAX_ITER):
        x_new = phi(x)
        history.append(x_new)

        if abs(x_new-x) <= eps and abs(f(x_new)) <= eps:
            return x_new, history, True, lam
        x = x_new

    return x, history, abs(f(x)) <= eps, lam


# ---------------------------------------------------------------------
# Нелинейные системы IV.12.4 г) и IV.12.6 б)
# ---------------------------------------------------------------------

def system_124g(z):
    x, y = z
    return np.array([
        np.sin(x + 2.0) - y - 1.5,
        x + np.cos(y - 2.0) - 0.5
    ], dtype=float)


def jacobian_124g(z):
    x, y = z
    return np.array([
        [np.cos(x + 2.0), -1.0],
        [1.0, -np.sin(y - 2.0)]
    ], dtype=float)


def system_126b(z):
    x, y = z
    return np.array([
        (x - 1.4)**2 - (y - 0.6)**2 - 1.0,
        4.2*x*x + 8.8*y*y - 1.42
    ], dtype=float)


def jacobian_126b(z):
    x, y = z
    return np.array([
        [2.0*(x - 1.4), -2.0*(y - 0.6)],
        [8.4*x, 17.6*y]
    ], dtype=float)


def system_newton(F, J, z0, eps=EPS):
    """Метод Ньютона для системы F(z)=0."""
    z = np.array(z0, dtype=float)
    history = [float(np.linalg.norm(F(z), ord=2))]

    for _ in range(MAX_ITER):
        matrix = J(z)
        try:
            delta = np.linalg.solve(matrix, -F(z))
        except np.linalg.LinAlgError:
            return z, history, False

        z_new = z + delta
        norm_f = float(np.linalg.norm(F(z_new), ord=2))
        history.append(norm_f)

        if np.linalg.norm(delta, ord=2) <= eps and norm_f <= eps:
            return z_new, history, True
        z = z_new

    return z, history, history[-1] <= eps


def system_fixed_point(F, J, z0, eps=EPS):
    """
    Метод простой итерации для системы:
       z_(k+1) = z_k - B F(z_k),
    где B = J(z0)^(-1) — фиксированная матрица.
    В отличие от Ньютона, матрица B не пересчитывается на каждой итерации.
    """
    z = np.array(z0, dtype=float)
    try:
        B = np.linalg.inv(J(z))
    except np.linalg.LinAlgError:
        return z, [float(np.linalg.norm(F(z)))], False

    history = [float(np.linalg.norm(F(z), ord=2))]

    for _ in range(MAX_ITER):
        z_new = z - B @ F(z)
        norm_f = float(np.linalg.norm(F(z_new), ord=2))
        history.append(norm_f)

        if np.linalg.norm(z_new-z, ord=2) <= eps and norm_f <= eps:
            return z_new, history, True
        z = z_new

    return z, history, history[-1] <= eps


# ---------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------

def plot_scalar_task(name, task, output_name):
    f = task["f"]
    lo, hi = task["plot_range"]
    xx = np.linspace(lo, hi, 800)
    yy = f(xx)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(xx, yy, label="f(x)", linewidth=2)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(name + " — график для локализации корней")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / output_name, dpi=190)
    plt.close(fig)


def plot_scalar_convergence(name, histories, output_name):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method, values in histories.items():
        errors = []
        root = values[-1]
        for value in values:
            errors.append(max(abs(value-root), np.finfo(float).tiny))
        ax.semilogy(range(len(errors)), errors, marker="o", markersize=3,
                    linewidth=1.7, label=method)

    ax.set_xlabel("Итерация k")
    ax.set_ylabel("Оценка ошибки |x_k - x*| (логарифмический масштаб)")
    ax.set_title(name + " — сравнение итерационных методов")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / output_name, dpi=190)
    plt.close(fig)


def plot_system_contours(name, F, ranges, output_name, roots):
    (xmin, xmax), (ymin, ymax) = ranges
    xx = np.linspace(xmin, xmax, 500)
    yy = np.linspace(ymin, ymax, 500)
    X, Y = np.meshgrid(xx, yy)
    Z1 = np.zeros_like(X)
    Z2 = np.zeros_like(X)

    for i in range(Y.shape[0]):
        for j in range(X.shape[1]):
            vals = F([X[i, j], Y[i, j]])
            Z1[i, j], Z2[i, j] = vals[0], vals[1]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.contour(X, Y, Z1, levels=[0], linewidths=2)
    ax.contour(X, Y, Z2, levels=[0], linewidths=2, linestyles="--")

    for idx, root in enumerate(roots, start=1):
        ax.scatter(root[0], root[1], marker="o", s=55, zorder=5,
                   label=f"Точка пересечения {idx}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(name + " — точки пересечения кривых")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / output_name, dpi=190)
    plt.close(fig)


def plot_system_convergence(name, histories, output_name):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method, values in histories.items():
        ax.semilogy(range(len(values)),
                    np.maximum(values, np.finfo(float).tiny),
                    marker="o", markersize=3, linewidth=1.7, label=method)

    ax.set_xlabel("Итерация k")
    ax.set_ylabel(r"Норма невязки $\|F(x_k,y_k)\|_2$")
    ax.set_title(name + " — сходимость методов")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / output_name, dpi=190)
    plt.close(fig)


# ---------------------------------------------------------------------
# Запуск и сохранение результатов
# ---------------------------------------------------------------------

def main():
    print("="*78)
    print("ЛАБОРАТОРНАЯ №3 — НЕЛИНЕЙНЫЕ УРАВНЕНИЯ И СИСТЕМЫ")
    print("="*78)

    scalar_rows = []
    scalar_plot_index = 1

    for name, task in SCALAR_TASKS.items():
        f, df = task["f"], task["df"]
        print("\\n" + name)

        plot_scalar_task(name, task, f"{scalar_plot_index:02d}_scalar_function.png")
        scalar_plot_index += 1

        for bracket_index, (a, b) in enumerate(task["brackets"], start=1):
            root_bis, hist_bis, ok_bis = bisection(f, a, b)
            root_new, hist_new, ok_new = scalar_newton(f, df, (a+b)/2.0)
            root_pic, hist_pic, ok_pic, lam = scalar_fixed_point(f, df, a, b)

            print(f"  Интервал локализации [{a:g}, {b:g}]")
            print(f"    Деление пополам: x = {root_bis:.12f}, итераций = {len(hist_bis)}, |f(x)| = {abs(f(root_bis)):.3e}, успех = {ok_bis}")
            print(f"    Метод Ньютона:   x = {root_new:.12f}, итераций = {len(hist_new)-1}, |f(x)| = {abs(f(root_new)):.3e}, успех = {ok_new}")
            print(f"    Простая итерация: x = {root_pic:.12f}, итераций = {len(hist_pic)-1}, |f(x)| = {abs(f(root_pic)):.3e}, lambda = {lam:.6g}, успех = {ok_pic}")

            scalar_rows.extend([
                [name, f"[{a}; {b}]", "Деление пополам", root_bis, len(hist_bis), abs(f(root_bis)), ok_bis],
                [name, f"[{a}; {b}]", "Ньютон", root_new, len(hist_new)-1, abs(f(root_new)), ok_new],
                [name, f"[{a}; {b}]", "Простая итерация", root_pic, len(hist_pic)-1, abs(f(root_pic)), ok_pic],
            ])

            plot_scalar_convergence(
                name + f", интервал [{a:g}; {b:g}]",
                {
                    "Деление пополам": hist_bis,
                    "Ньютон": hist_new,
                    "Простая итерация": hist_pic,
                },
                f"{scalar_plot_index:02d}_scalar_convergence_{bracket_index}.png"
            )
            scalar_plot_index += 1

    with (OUT / "scalar_results.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Задача", "Интервал", "Метод", "Корень", "Итерации", "|f(x)|", "Сходимость"])
        writer.writerows(scalar_rows)

    # IV.12.4 г) — одна точка пересечения.
    print("\\nIV.12.4 г)")
    F, J = system_124g, jacobian_124g
    start = np.array([1.3, -1.7])
    root_n, hist_n, ok_n = system_newton(F, J, start)
    root_p, hist_p, ok_p = system_fixed_point(F, J, start)
    print(f"  Начальное приближение: ({start[0]:.4f}, {start[1]:.4f})")
    print(f"  Ньютон: ({root_n[0]:.12f}, {root_n[1]:.12f}), итераций = {len(hist_n)-1}, невязка = {np.linalg.norm(F(root_n)):.3e}, успех = {ok_n}")
    print(f"  Простая итерация: ({root_p[0]:.12f}, {root_p[1]:.12f}), итераций = {len(hist_p)-1}, невязка = {np.linalg.norm(F(root_p)):.3e}, успех = {ok_p}")

    plot_system_contours(
        "IV.12.4 г)", F, ((-1.0, 3.0), (-3.0, 2.0)),
        "10_system_124g_intersection.png", [root_n]
    )
    plot_system_convergence(
        "IV.12.4 г)", {"Ньютон": hist_n, "Простая итерация": hist_p},
        "11_system_124g_convergence.png"
    )

    # IV.12.6 б) — все найденные точки пересечения.
    print("\\nIV.12.6 б)")
    F, J = system_126b, jacobian_126b
    starts = [
        np.array([-0.02, -0.40]),
        np.array([0.36, 0.32]),
    ]
    system_rows = []
    all_roots = []
    histories_for_plot = {}

    for idx, start in enumerate(starts, start=1):
        root_n, hist_n, ok_n = system_newton(F, J, start)
        root_p, hist_p, ok_p = system_fixed_point(F, J, start)
        all_roots.append(root_n)

        print(f"  Точка {idx}, начальное приближение ({start[0]:.4f}, {start[1]:.4f})")
        print(f"    Ньютон: ({root_n[0]:.12f}, {root_n[1]:.12f}), итераций = {len(hist_n)-1}, невязка = {np.linalg.norm(F(root_n)):.3e}, успех = {ok_n}")
        print(f"    Простая итерация: ({root_p[0]:.12f}, {root_p[1]:.12f}), итераций = {len(hist_p)-1}, невязка = {np.linalg.norm(F(root_p)):.3e}, успех = {ok_p}")

        system_rows.append(["IV.12.6 б)", idx, "Ньютон", root_n[0], root_n[1],
                            len(hist_n)-1, np.linalg.norm(F(root_n)), ok_n])
        system_rows.append(["IV.12.6 б)", idx, "Простая итерация", root_p[0], root_p[1],
                            len(hist_p)-1, np.linalg.norm(F(root_p)), ok_p])

        histories_for_plot[f"Ньютон, корень {idx}"] = hist_n
        histories_for_plot[f"Простая итерация, корень {idx}"] = hist_p

    plot_system_contours(
        "IV.12.6 б)", F, ((-0.7, 0.8), (-0.6, 0.6)),
        "12_system_126b_all_intersections.png", all_roots
    )
    plot_system_convergence(
        "IV.12.6 б)", histories_for_plot,
        "13_system_126b_convergence.png"
    )

    with (OUT / "system_results.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Задача", "Номер точки", "Метод", "x", "y", "Итерации", "Норма невязки", "Сходимость"])
        writer.writerows(system_rows)

    print("\\n" + "="*78)
    print("РАСЧЁТ ЗАВЕРШЁН")
    print(f"Файлы и графики сохранены в: {OUT.resolve()}")
    print("Таблицы: scalar_results.csv, system_results.csv")
    print("="*78)


if __name__ == "__main__":
    main()
