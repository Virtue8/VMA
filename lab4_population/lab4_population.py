"""
Лабораторная работа: методы приближения функций.
Задача интерполяции и экстраполяции численности населения (тыс. человек).

Объект по умолчанию: Ивановская область.
При необходимости можно переключить DATASET = "northeast_rus"
(суммарное население Ивановской, Владимирской, Костромской и Ярославской областей).

Обучающая сетка: равномерные узлы 2000, 2005, 2010, 2015, 2020 (шаг 5 лет,
полином Ньютона 4-й степени — без взрывных осцилляций на неравномерной сетке).
Контрольная выборка: 2021–2025 гг. (сравнение с фактическими значениями,
включая 2025 год), а также промежуточные узлы 2011–2014 и 2016–2019 для
оценки внутренней интерполяции.
Масштабирование времени: t = (год - 2010) / 10.
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

DATASET = "northeast_rus"  # "ivanovo" или "northeast_rus"
OUT = Path("results_lab4")
OUT.mkdir(exist_ok=True)

# Все доступные годы и данные по Ивановской области (тыс. человек)
ALL_YEARS = np.array(
    [2000, 2005, 2010, 2011, 2012, 2013, 2014, 2015,
     2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
    dtype=float,
)

IVANOVO_POP = np.array(
    [1194.6, 1116.7, 1067.8, 1060.1, 1049.1, 1039.2, 1028.5, 1017.4,
     1005.2, 993.8, 980.6, 965.3, 953.6, 938.8, 924.1, 914.7, 902.1, 897.869],
    dtype=float,
)

# Данные по остальным областям Северо-Восточной Руси (2000–2023)
VLADIMIR_23 = np.array(
    [1575.5, 1497.6, 1449.8, 1441.1, 1433.6, 1425.0, 1418.2, 1412.1,
     1405.5, 1399.8, 1390.2, 1379.4, 1373.7, 1359.0, 1342.2, 1325.5],
    dtype=float,
)
KOSTROMA_23 = np.array(
    [761.9, 712.0, 672.9, 666.4, 657.8, 651.1, 644.6, 638.7,
     631.8, 624.5, 615.7, 605.7, 598.0, 589.2, 578.0, 571.9],
    dtype=float,
)
YAROSLAVL_23 = np.array(
    [1406.1, 1329.8, 1280.1, 1271.0, 1269.1, 1267.8, 1265.9, 1263.8,
     1262.1, 1258.9, 1251.9, 1243.8, 1235.6, 1221.7, 1205.6, 1194.6],
    dtype=float,
)

if DATASET == "ivanovo":
    YEARS = ALL_YEARS
    POP = IVANOVO_POP
    TRAIN_NODE_YEARS = np.array([2000.0, 2005.0, 2010.0, 2015.0, 2020.0])
    CUTOFF_YEAR = 2020.0
    TITLE_OBJECT = "Ивановская область"
elif DATASET == "northeast_rus":
    YEARS = ALL_YEARS[:16]
    POP = VLADIMIR_23 + IVANOVO_POP[:16] + KOSTROMA_23 + YAROSLAVL_23
    TRAIN_NODE_YEARS = np.array([2000.0, 2005.0, 2010.0, 2015.0, 2020.0])
    CUTOFF_YEAR = 2020.0
    TITLE_OBJECT = "Северо-Восточная Русь (4 области, 2000–2023)"
else:
    raise ValueError(f"Неизвестный режим DATASET={DATASET!r}")

# Равномерные узлы интерполяции / построения моделей (2000–2020, шаг 5 лет)
node_mask = np.isin(YEARS, TRAIN_NODE_YEARS)
X_NODES_YEAR = YEARS[node_mask]
Y_NODES = POP[node_mask]
T_NODES = (X_NODES_YEAR - 2010.0) / 10.0

# Полная обучающая выборка для МНК (все известные точки до CUTOFF_YEAR включительно)
ls_train_mask = YEARS <= CUTOFF_YEAR
X_LS_YEAR = YEARS[ls_train_mask]
Y_LS = POP[ls_train_mask]
T_LS = (X_LS_YEAR - 2010.0) / 10.0

# Промежуточные точки внутри [2000, 2020] (проверка внутренней интерполяции)
INTERP_MASK = (YEARS > 2000.0) & (YEARS < CUTOFF_YEAR) & (~node_mask)
X_INTERP_YEAR = YEARS[INTERP_MASK]
Y_INTERP = POP[INTERP_MASK]
T_INTERP = (X_INTERP_YEAR - 2010.0) / 10.0

# Контрольная выборка за пределами CUTOFF_YEAR (проверка экстраполяции)
EXTRAP_MASK = YEARS > CUTOFF_YEAR
X_EXTRAP_YEAR = YEARS[EXTRAP_MASK]
Y_EXTRAP = POP[EXTRAP_MASK]
T_EXTRAP = (X_EXTRAP_YEAR - 2010.0) / 10.0


def newton_coefficients(nodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Вычисляет коэффициенты полинома Ньютона через разделённые разности."""
    nodes = np.asarray(nodes, dtype=float)
    dd = np.asarray(values, dtype=float).copy()
    n = len(nodes)
    coeffs = np.empty(n, dtype=float)
    coeffs[0] = dd[0]
    for order in range(1, n):
        dd = (dd[1:] - dd[:-1]) / (nodes[order:] - nodes[:-order])
        coeffs[order] = dd[0]
    return coeffs


def newton_evaluate(nodes: np.ndarray, coeffs: np.ndarray, q) -> np.ndarray:
    """Вычисляет значение полинома Ньютона в точках q по схеме Горнера."""
    q_arr = np.asarray(q, dtype=float)
    acc = np.full_like(q_arr, coeffs[-1], dtype=float)
    for k in range(len(coeffs) - 2, -1, -1):
        acc = coeffs[k] + (q_arr - nodes[k]) * acc
    return acc


def thomas_solve(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """
    Собственная реализация метода прогонки (алгоритма Томаса) для трёхдиагональной СЛАУ:
        a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i],   i = 0 .. n-1.
    Элементы a[0] и c[n-1] не используются.
    """
    n = len(b)
    if n == 0:
        return np.array([], dtype=float)
    if not (len(a) == len(c) == len(d) == n):
        raise ValueError("Векторы a, b, c, d должны иметь одинаковую длину.")

    alpha = np.zeros(n, dtype=float)
    beta = np.zeros(n, dtype=float)

    if abs(b[0]) < 1e-14:
        raise ZeroDivisionError("Нулевой ведущий элемент b[0] в методе прогонки.")
    alpha[0] = c[0] / b[0] if n > 1 else 0.0
    beta[0] = d[0] / b[0]

    for i in range(1, n):
        denom = b[i] - a[i] * alpha[i - 1]
        if abs(denom) < 1e-14:
            raise ZeroDivisionError(f"Вырождение на шаге прогонки i={i}.")
        alpha[i] = c[i] / denom if i < n - 1 else 0.0
        beta[i] = (d[i] - a[i] * beta[i - 1]) / denom

    x = np.zeros(n, dtype=float)
    x[-1] = beta[-1]
    for i in range(n - 2, -1, -1):
        x[i] = beta[i] - alpha[i] * x[i + 1]
    return x


def natural_spline_moments(nodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    Находит вторые производные (моменты M_i = S''(t_i)) натурального кубического
    сплайна с граничными условиями M_0 = M_n = 0 методом прогонки Томаса.
    """
    nodes = np.asarray(nodes, dtype=float)
    values = np.asarray(values, dtype=float)
    n = len(nodes) - 1
    moments = np.zeros(len(nodes), dtype=float)
    if n < 2:
        return moments

    h = np.diff(nodes)
    if np.any(h <= 0):
        raise ValueError("Узлы сетки должны быть строго возрастающими.")

    m = n - 1  # внутренние узлы i = 1 .. n-1
    a = np.zeros(m, dtype=float)
    b = np.zeros(m, dtype=float)
    c = np.zeros(m, dtype=float)
    rhs = np.zeros(m, dtype=float)

    for j in range(m):
        i = j + 1
        b[j] = 2.0 * (h[i - 1] + h[i])
        if j > 0:
            a[j] = h[i - 1]
        if j < m - 1:
            c[j] = h[i]
        rhs[j] = 6.0 * (
            (values[i + 1] - values[i]) / h[i] - (values[i] - values[i - 1]) / h[i - 1]
        )

    moments[1:-1] = thomas_solve(a, b, c, rhs)
    return moments


def spline_evaluate(nodes: np.ndarray, values: np.ndarray, moments: np.ndarray, q) -> np.ndarray:
    """
    Вычисляет натуральный кубический сплайн в точках q.
    Вне [nodes[0], nodes[-1]] используется продолжение крайнего сегмента.
    """
    nodes = np.asarray(nodes, dtype=float)
    values = np.asarray(values, dtype=float)
    moments = np.asarray(moments, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    out = np.empty_like(q_arr, dtype=float)

    for idx, z in np.ndenumerate(q_arr):
        seg = int(np.searchsorted(nodes, z, side="right")) - 1
        seg = max(0, min(seg, len(nodes) - 2))
        t0, t1 = nodes[seg], nodes[seg + 1]
        y0, y1 = values[seg], values[seg + 1]
        m0, m1 = moments[seg], moments[seg + 1]
        h = t1 - t0

        A = (t1 - z) / h
        B = (z - t0) / h
        out[idx] = (
            m0 * (A ** 3) * (h ** 2) / 6.0
            + m1 * (B ** 3) * (h ** 2) / 6.0
            + (y0 - m0 * (h ** 2) / 6.0) * A
            + (y1 - m1 * (h ** 2) / 6.0) * B
        )
    return out


def evaluate_all_models(t_query, n_coeffs: np.ndarray, moments: np.ndarray, ls_models: dict) -> dict:
    """Возвращает словарь прогнозов всех моделей в точках t_query."""
    deg = len(T_NODES) - 1
    return {
        f"Ньютон (deg {deg})": newton_evaluate(T_NODES, n_coeffs, t_query),
        "Сплайн (прогонка)": spline_evaluate(T_NODES, Y_NODES, moments, t_query),
        "МНК (deg 1)": np.polyval(ls_models[1], t_query),
        "МНК (deg 2)": np.polyval(ls_models[2], t_query),
        "МНК (deg 3)": np.polyval(ls_models[3], t_query),
    }


def main() -> None:
    n_coeffs = newton_coefficients(T_NODES, Y_NODES)
    moments = natural_spline_moments(T_NODES, Y_NODES)
    ls_models = {deg: np.polyfit(T_LS, Y_LS, deg) for deg in (1, 2, 3)}

    interp_preds = evaluate_all_models(T_INTERP, n_coeffs, moments, ls_models)
    extrap_preds = evaluate_all_models(T_EXTRAP, n_coeffs, moments, ls_models)

    print(f"=== {TITLE_OBJECT}: проверка экстраполяции ({int(CUTOFF_YEAR)+1}–{int(YEARS[-1])}, тыс. чел.) ===")
    header = "Год  | Факт     | " + " | ".join(f"{name:<16}" for name in extrap_preds)
    print(header)
    print("-" * len(header))
    for i, yr in enumerate(X_EXTRAP_YEAR):
        vals = " | ".join(f"{extrap_preds[name][i]:16.3f}" for name in extrap_preds)
        print(f"{int(yr)} | {Y_EXTRAP[i]:8.3f} | {vals}")

    # 1. Единый график всех моделей на всём диапазоне
    grid_year = np.linspace(YEARS[0], YEARS[-1], 600)
    grid_t = (grid_year - 2010.0) / 10.0
    grid_preds = evaluate_all_models(grid_t, n_coeffs, moments, ls_models)

    plt.figure(figsize=(11.5, 6.4))
    plt.scatter(YEARS, POP, color="black", label="Фактические данные", zorder=6)
    plt.scatter(X_NODES_YEAR, Y_NODES, facecolors="none", edgecolors="tab:blue", s=95, linewidths=1.8,
                label="Узлы интерполяции/сплайна (шаг 5 лет)", zorder=7)
    styles = {
        list(grid_preds.keys())[0]: "-",
        "Сплайн (прогонка)": "-",
        "МНК (deg 1)": "--",
        "МНК (deg 2)": "-.",
        "МНК (deg 3)": ":",
    }
    for name, series in grid_preds.items():
        plt.plot(grid_year, series, linestyle=styles.get(name, "-"), linewidth=2.0, label=name)
    plt.axvline(CUTOFF_YEAR, color="gray", linestyle="--", linewidth=1.2, label=f"Граница экстраполяции ({int(CUTOFF_YEAR)})")
    plt.xlabel("Год")
    plt.ylabel("Население, тыс. чел.")
    plt.title(f"Сравнение методов интерполяции и экстраполяции: {TITLE_OBJECT}")
    plt.grid(True, linestyle=":")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "01_methods_comparison.png", dpi=180)
    plt.close()

    # 2. Абсолютная ошибка на контрольных годах экстраполяции
    plt.figure(figsize=(10.5, 5.8))
    for name, vals in extrap_preds.items():
        plt.plot(X_EXTRAP_YEAR, np.abs(vals - Y_EXTRAP), marker="o", linewidth=2.0, label=name)
    plt.xticks(X_EXTRAP_YEAR.astype(int))
    plt.xlabel("Контрольный год")
    plt.ylabel("Абсолютная ошибка |прогноз - факт|, тыс. чел.")
    plt.title(f"Ошибка экстраполяции на контрольных годах: {TITLE_OBJECT}")
    plt.grid(True, linestyle=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "02_extrapolation_errors.png", dpi=180)
    plt.close()

    # 3. Ошибка на промежуточных узлах внутри [2000, 2020] (проверка интерполяции)
    if len(X_INTERP_YEAR) > 0:
        plt.figure(figsize=(10.5, 5.6))
        for name, vals in interp_preds.items():
            plt.plot(X_INTERP_YEAR, np.abs(vals - Y_INTERP), marker="s", linewidth=1.8, label=name)
        plt.xlabel("Год (внутри интервала 2000–2020)")
        plt.ylabel("Абсолютная ошибка |прогноз - факт|, тыс. чел.")
        plt.title(f"Точность на промежуточных точках сетки: {TITLE_OBJECT}")
        plt.grid(True, linestyle=":")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "03_interpolation_errors.png", dpi=180)
        plt.close()

    # 4. Моменты натурального кубического сплайна M_i
    plt.figure(figsize=(9.5, 5.0))
    plt.plot(X_NODES_YEAR, moments, marker="o", linewidth=2.0, color="tab:green")
    plt.axhline(0.0, color="black", linewidth=0.9)
    plt.xticks(X_NODES_YEAR.astype(int))
    plt.xlabel("Узловой год")
    plt.ylabel("Момент M_i = S''(t_i)")
    plt.title(f"Вторые производные натурального кубического сплайна: {TITLE_OBJECT}")
    plt.grid(True, linestyle=":")
    plt.tight_layout()
    plt.savefig(OUT / "04_spline_moments.png", dpi=180)
    plt.close()

    # Экспорт CSV для экстраполяции и коэффициентов МНК
    with (OUT / "extrapolation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Год", "Метод", "Прогноз_тыс", "Факт_тыс", "Абс_ошибка_тыс", "Отн_ошибка_pct"])
        for i, yr in enumerate(X_EXTRAP_YEAR):
            fact = Y_EXTRAP[i]
            for name, vals in extrap_preds.items():
                pred = vals[i]
                abs_err = abs(pred - fact)
                rel_err = abs_err / fact * 100.0
                writer.writerow([int(yr), name, f"{pred:.6f}", f"{fact:.3f}", f"{abs_err:.6f}", f"{rel_err:.6f}"])

    with (OUT / "ls_coefficients.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Степень", "Коэффициенты_по_t=(год-2010)/10_от_старшего_к_свободному"])
        for deg, coeff in ls_models.items():
            writer.writerow([deg, "; ".join(f"{c:.12g}" for c in coeff)])

    print("\nКоэффициенты полинома Ньютона (по t = (год - 2010) / 10):")
    print(n_coeffs)
    print("\nМоменты сплайна M_i (прогонка Томаса):")
    print(moments)
    print("\nКоэффициенты МНК (по t = (год - 2010) / 10):")
    for deg, coeff in ls_models.items():
        print(f"Степень {deg}: {coeff}")
    print(f"\nРезультаты сохранены в: {OUT.resolve()}")

# --- 5. Оценка численности населения до 2035 года (все методы) ---
    T_ALL = (YEARS - 2010.0) / 10.0
    future_years = np.arange(int(YEARS[-1]), 2036, dtype=float)
    T_FUTURE = (future_years - 2010.0) / 10.0

    ls_all_1 = np.polyfit(T_ALL, POP, 1)
    ls_all_2 = np.polyfit(T_ALL, POP, 2)
    ls_all_3 = np.polyfit(T_ALL, POP, 3)

    exp_params = np.polyfit(T_ALL, np.log(POP), 1)
    exp_predict = lambda t: np.exp(np.polyval(exp_params, t))

    n_coeffs_all = newton_coefficients(T_ALL, POP)
    moments_all = natural_spline_moments(T_ALL, POP)

    def eval_2035(t_arr):
        return {
            "МНК (deg 1)": np.polyval(ls_all_1, t_arr),
            "МНК (deg 2)": np.polyval(ls_all_2, t_arr),
            "МНК (deg 3)": np.polyval(ls_all_3, t_arr),
            "Экспонента": exp_predict(t_arr),
            f"Ньютон (deg {len(T_ALL) - 1})": newton_evaluate(T_ALL, n_coeffs_all, t_arr),
            "Сплайн (прогонка)": spline_evaluate(T_ALL, POP, moments_all, t_arr),
        }

    forecast_table = eval_2035(T_FUTURE)

    print(f"\n=== Прогнозная оценка до 2035 года ({TITLE_OBJECT}, тыс. чел.) ===")
    f_header = "Год  | " + " | ".join(f"{name:<18}" for name in forecast_table)
    print(f_header)
    print("-" * len(f_header))
    for i, yr in enumerate(future_years):
        if int(yr) in (2025, 2027, 2030, 2033, 2035):
            row = " | ".join(f"{forecast_table[name][i]:18.2f}" for name in forecast_table)
            print(f"{int(yr)} | {row}")

    full_grid_year = np.linspace(YEARS[0], 2035.0, 800)
    full_grid_t = (full_grid_year - 2010.0) / 10.0
    full_grid_preds = eval_2035(full_grid_t)

    plt.figure(figsize=(12, 6.5))
    plt.scatter(YEARS, POP, color="black", label="Фактические данные", zorder=6)
    for name, series in full_grid_preds.items():
        plt.plot(full_grid_year, series, linewidth=2.0, label=name)
    plt.axvline(YEARS[-1], color="gray", linestyle="--", linewidth=1.2, label=f"Начало прогноза ({int(YEARS[-1])})")

    # Ограничиваем масштаб по Y, чтобы улетающий полином не сплющил остальные кривые
    y_min = float(np.min(POP)) * 0.75
    y_max = float(np.max(POP)) * 1.15
    plt.ylim(y_min, y_max)

    plt.xlabel("Год")
    plt.ylabel("Население, тыс. чел.")
    plt.title(f"Оценка численности населения до 2035 года: {TITLE_OBJECT}")
    plt.grid(True, linestyle=":")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "05_forecast_2035.png", dpi=180)
    plt.close()
    

if __name__ == "__main__":
    main()