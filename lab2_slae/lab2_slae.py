"""
Вычислительная математика — задание преподавателя, пункт II.10.5, вариант д).

Система Ax = b, n = 100:
    A[i, i] = 10;
    A[i, j] = 1, если 0 < |i-j| <= 4;
    A[i, j] = 0 в остальных случаях;
    b = (1, 2, ..., 100)^T.

Реализованы:
1. Метод Гаусса с частичным выбором главного элемента.
2. LU-разложение с выбором главного элемента (PA = LU).
3. Метод Якоби.
4. Метод Гаусса — Зейделя.
5. Метод верхней релаксации (SOR).
6. Градиентный метод (наискорейший спуск для SPD-матрицы).
7. Метод минимальных невязок.
8. Метод сопряжённых градиентов (CG).
9. Стабилизированный метод бисопряжённых градиентов (BiCGSTAB).

Для итерационных методов строятся графики нормы невязки в логарифмическом
масштабе. Дополнительно вычисляются lambda_min, lambda_max и число
обусловленности mu_2(A) = ||A||_2 * ||A^(-1)||_2.

Зависимости: numpy, matplotlib
Установка: python -m pip install numpy matplotlib
Запуск: python lab2_slae.py
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


# --------------------------- Параметры задачи ---------------------------

N = 100
DIAGONAL = 10.0
BANDWIDTH = 4

# Критерий останова: ||b - A x_k||_2 <= TOL * ||b||_2
TOL = 1e-10
MAX_ITER = 20_000

# Параметр SOR. Для этой задачи матрица симметричная и положительно
# определённая; omega=1 соответствует обычному методу Зейделя.
OMEGA = 1.15

OUTPUT_DIR = Path("results_lab2")
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------- Построение СЛАУ ----------------------------

def build_system(n=N):
    """Формирует матрицу A и вектор b согласно варианту д)."""
    A = np.zeros((n, n), dtype=float)

    for i in range(n):
        A[i, i] = DIAGONAL
        left = max(0, i - BANDWIDTH)
        right = min(n, i + BANDWIDTH + 1)

        for j in range(left, right):
            if i != j:
                A[i, j] = 1.0

    b = np.arange(1, n + 1, dtype=float)
    return A, b


def residual_vector(A, x, b):
    """Вектор невязки r = b - A x."""
    return b - A @ x


def residual_norm(A, x, b):
    """Евклидова норма невязки ||b - A x||_2."""
    return float(np.linalg.norm(residual_vector(A, x, b), ord=2))


def stopping_threshold(b):
    """Абсолютный порог, соответствующий относительной точности TOL."""
    return TOL * float(np.linalg.norm(b, ord=2))


def check_stop(A, x, b, tol):
    return residual_norm(A, x, b) <= tol


# ---------------------- Прямые методы решения ---------------------------

def gaussian_elimination(A, b):
    """Метод Гаусса с частичным выбором главного элемента."""
    M = A.astype(float).copy()
    rhs = b.astype(float).copy()
    n = len(rhs)

    for k in range(n - 1):
        pivot_row = k + int(np.argmax(np.abs(M[k:, k])))

        if abs(M[pivot_row, k]) < 1e-14:
            raise np.linalg.LinAlgError("Нулевой ведущий элемент: матрица вырождена.")

        if pivot_row != k:
            M[[k, pivot_row]] = M[[pivot_row, k]]
            rhs[[k, pivot_row]] = rhs[[pivot_row, k]]

        multipliers = M[k + 1:, k] / M[k, k]
        M[k + 1:, k:] -= multipliers[:, None] * M[k, k:]
        rhs[k + 1:] -= multipliers * rhs[k]

    if abs(M[-1, -1]) < 1e-14:
        raise np.linalg.LinAlgError("Нулевой последний ведущий элемент.")

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (rhs[i] - M[i, i + 1:] @ x[i + 1:]) / M[i, i]

    return x


def lu_factorization(A):
    """
    LU-разложение с перестановками строк: P A = L U.
    Возвращает L, U и массив перестановок piv.
    """
    U = A.astype(float).copy()
    n = U.shape[0]
    L = np.eye(n)
    piv = np.arange(n)

    for k in range(n - 1):
        pivot_row = k + int(np.argmax(np.abs(U[k:, k])))

        if abs(U[pivot_row, k]) < 1e-14:
            raise np.linalg.LinAlgError("Матрица вырождена: LU-разложение невозможно.")

        if pivot_row != k:
            U[[k, pivot_row]] = U[[pivot_row, k]]
            piv[[k, pivot_row]] = piv[[pivot_row, k]]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        factors = U[k + 1:, k] / U[k, k]
        L[k + 1:, k] = factors
        U[k + 1:, k:] -= factors[:, None] * U[k, k:]

    if abs(U[-1, -1]) < 1e-14:
        raise np.linalg.LinAlgError("Матрица вырождена: последний pivot равен нулю.")

    return L, U, piv


def lu_solve(L, U, piv, b):
    """Решает Ax=b по уже найденному разложению P A = L U."""
    rhs = b[piv]
    n = len(rhs)

    # Прямая подстановка: L y = P b.
    y = np.zeros(n)
    for i in range(n):
        y[i] = rhs[i] - L[i, :i] @ y[:i]

    # Обратная подстановка: U x = y.
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]

    return x


# ------------------------- Итерационные методы --------------------------

def jacobi(A, b):
    """Метод Якоби; начальное приближение x_0 = 0."""
    D = np.diag(A)
    R = A - np.diagflat(D)
    x = np.zeros_like(b, dtype=float)
    tol = stopping_threshold(b)
    history = [residual_norm(A, x, b)]

    for _ in range(MAX_ITER):
        x_new = (b - R @ x) / D
        x = x_new
        history.append(residual_norm(A, x, b))

        if history[-1] <= tol:
            return x, history, True
        if not np.isfinite(history[-1]):
            break

    return x, history, False


def gauss_seidel(A, b):
    """Обычный метод Гаусса — Зейделя (omega = 1)."""
    n = len(b)
    x = np.zeros(n)
    tol = stopping_threshold(b)
    history = [residual_norm(A, x, b)]

    for _ in range(MAX_ITER):
        for i in range(n):
            left_sum = A[i, :i] @ x[:i]       # уже обновлённые компоненты
            right_sum = A[i, i + 1:] @ x[i + 1:]  # ещё не обновлённые
            x[i] = (b[i] - left_sum - right_sum) / A[i, i]

        history.append(residual_norm(A, x, b))

        if history[-1] <= tol:
            return x, history, True
        if not np.isfinite(history[-1]):
            break

    return x, history, False


def sor(A, b, omega=OMEGA):
    """Метод верхней релаксации; omega=1 превращает его в метод Зейделя."""
    if not (0.0 < omega < 2.0):
        raise ValueError("Для SOR требуется 0 < omega < 2.")

    n = len(b)
    x = np.zeros(n)
    tol = stopping_threshold(b)
    history = [residual_norm(A, x, b)]

    for _ in range(MAX_ITER):
        for i in range(n):
            gs_value = (
                b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]
            ) / A[i, i]
            x[i] = (1.0 - omega) * x[i] + omega * gs_value

        history.append(residual_norm(A, x, b))

        if history[-1] <= tol:
            return x, history, True
        if not np.isfinite(history[-1]):
            break

    return x, history, False


def gradient_descent(A, b):
    """
    Градиентный метод для SPD-системы.
    alpha_k = (r_k, r_k) / (A r_k, r_k), r_k = b - A x_k.
    """
    x = np.zeros_like(b, dtype=float)
    tol = stopping_threshold(b)
    history = [residual_norm(A, x, b)]

    for _ in range(MAX_ITER):
        r = residual_vector(A, x, b)
        if np.linalg.norm(r) <= tol:
            return x, history, True

        Ar = A @ r
        denominator = float(r @ Ar)
        if denominator <= 0.0 or not np.isfinite(denominator):
            break

        alpha = float(r @ r) / denominator
        x = x + alpha * r
        history.append(residual_norm(A, x, b))

        if history[-1] <= tol:
            return x, history, True
        if not np.isfinite(history[-1]):
            break

    return x, history, False


def minimal_residual(A, b):
    """
    Метод минимальных невязок.
    alpha_k = (A r_k, r_k) / (A r_k, A r_k).
    """
    x = np.zeros_like(b, dtype=float)
    tol = stopping_threshold(b)
    history = [residual_norm(A, x, b)]

    for _ in range(MAX_ITER):
        r = residual_vector(A, x, b)
        if np.linalg.norm(r) <= tol:
            return x, history, True

        Ar = A @ r
        denominator = float(Ar @ Ar)
        if denominator <= np.finfo(float).tiny or not np.isfinite(denominator):
            break

        alpha = float(Ar @ r) / denominator
        x = x + alpha * r
        history.append(residual_norm(A, x, b))

        if history[-1] <= tol:
            return x, history, True
        if not np.isfinite(history[-1]):
            break

    return x, history, False


def conjugate_gradients(A, b):
    """Метод сопряжённых градиентов для симметричной положительно определённой A."""
    x = np.zeros_like(b, dtype=float)
    r = residual_vector(A, x, b)
    p = r.copy()
    rr = float(r @ r)
    tol = stopping_threshold(b)
    history = [float(np.sqrt(rr))]

    for _ in range(MAX_ITER):
        if history[-1] <= tol:
            return x, history, True

        Ap = A @ p
        denominator = float(p @ Ap)
        if denominator <= 0.0 or not np.isfinite(denominator):
            break

        alpha = rr / denominator
        x = x + alpha * p
        r = r - alpha * Ap

        rr_new = float(r @ r)
        # В истории сохраняем норму фактической невязки b-Ax.
        current_norm = residual_norm(A, x, b)
        history.append(current_norm)

        if current_norm <= tol:
            return x, history, True

        if rr <= np.finfo(float).tiny:
            break

        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new

    return x, history, history[-1] <= tol


def bicgstab(A, b):
    """Стабилизированный метод бисопряжённых градиентов (BiCGSTAB)."""
    x = np.zeros_like(b, dtype=float)
    r = residual_vector(A, x, b)
    r_hat = r.copy()
    p = np.zeros_like(b)
    v = np.zeros_like(b)

    rho_old = 1.0
    alpha = 1.0
    omega = 1.0
    tol = stopping_threshold(b)
    history = [float(np.linalg.norm(r))]

    for _ in range(MAX_ITER):
        if history[-1] <= tol:
            return x, history, True

        rho = float(r_hat @ r)
        if abs(rho) < 1e-30:
            break

        beta = (rho / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = A @ p

        denominator = float(r_hat @ v)
        if abs(denominator) < 1e-30:
            break

        alpha = rho / denominator
        s = r - alpha * v

        if np.linalg.norm(s) <= tol:
            x = x + alpha * p
            history.append(residual_norm(A, x, b))
            return x, history, history[-1] <= tol

        t = A @ s
        tt = float(t @ t)
        if tt < 1e-30:
            break

        omega = float(t @ s) / tt
        x = x + alpha * p + omega * s
        r = s - omega * t

        # Контроль по фактической невязке, а не только по рекуррентной оценке.
        actual_norm = residual_norm(A, x, b)
        history.append(actual_norm)

        if actual_norm <= tol:
            return x, history, True
        if abs(omega) < 1e-30:
            break

        rho_old = rho

    return x, history, history[-1] <= tol


# ------------------------------ Отчёт -----------------------------------

def save_residual_plot(histories, output_dir):
    """Общий график сходимости всех итерационных методов."""
    fig, ax = plt.subplots(figsize=(11, 7))

    for name, history in histories.items():
        values = np.maximum(np.asarray(history), np.finfo(float).tiny)
        ax.semilogy(np.arange(len(values)), values, linewidth=1.8, label=name)

    ax.set_xlabel("Номер итерации k")
    ax.set_ylabel(r"Норма невязки $\|b-Ax_k\|_2$")
    ax.set_title("Сходимость итерационных методов (логарифмический масштаб)")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "01_residuals_all_methods.png", dpi=200)
    plt.show()


def save_gauss_seidel_plot(history, output_dir):
    """Отдельный график метода Зейделя для удобного анализа."""
    values = np.maximum(np.asarray(history), np.finfo(float).tiny)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.semilogy(np.arange(len(values)), values, marker="o", markersize=3,
                linewidth=1.8, label="Гаусс — Зейдель")
    ax.axhline(stopping_threshold(build_system()[1]), linestyle="--",
               linewidth=1.5, label="Порог останова")
    ax.set_xlabel("Номер итерации k")
    ax.set_ylabel(r"Норма невязки $\|b-Ax_k\|_2$")
    ax.set_title("Сходимость метода Гаусса — Зейделя")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "02_gauss_seidel.png", dpi=200)
    plt.show()


def main():
    A, b = build_system()
    n = len(b)
    symmetry_error = np.linalg.norm(A - A.T, ord=np.inf)

    # Спектральные характеристики и число обусловленности в 2-норме.
    eigenvalues = np.linalg.eigvalsh(A)
    lambda_min = float(eigenvalues[0])
    lambda_max = float(eigenvalues[-1])
    condition_2 = float(np.linalg.cond(A, 2))

    tol_abs = stopping_threshold(b)

    print("=" * 76)
    print("ВЫЧИСЛИТЕЛЬНАЯ МАТЕМАТИКА — II.10.5, ВАРИАНТ д)")
    print("=" * 76)
    print(f"Размерность системы: n = {n}")
    print(f"Диагональ матрицы: a_ii = {DIAGONAL:g}")
    print(f"Полуширина ленточной части: {BANDWIDTH}")
    print("Вектор правой части: b = (1, 2, ..., 100)^T")
    print(f"Проверка симметричности ||A-A^T||_inf = {symmetry_error:.3e}")
    print()
    print("СПЕКТРАЛЬНЫЕ ХАРАКТЕРИСТИКИ")
    print(f"lambda_min(A) = {lambda_min:.12e}")
    print(f"lambda_max(A) = {lambda_max:.12e}")
    print(f"mu_2(A) = ||A||_2 * ||A^(-1)||_2 = cond_2(A) = {condition_2:.12e}")
    print()
    print("КРИТЕРИЙ ОСТАНОВА ИТЕРАЦИОННЫХ МЕТОДОВ")
    print(f"||b-Ax_k||_2 <= {TOL:.1e} * ||b||_2")
    print(f"||b||_2 = {np.linalg.norm(b):.12e}")
    print(f"Абсолютный порог = {tol_abs:.12e}")
    print()

    # Прямые методы.
    x_gauss = gaussian_elimination(A, b)
    L, U, piv = lu_factorization(A)
    x_lu = lu_solve(L, U, piv, b)

    # Итерационные методы.
    method_functions = [
        ("Якоби", lambda: jacobi(A, b)),
        ("Гаусс — Зейдель", lambda: gauss_seidel(A, b)),
        (f"SOR (omega={OMEGA})", lambda: sor(A, b, OMEGA)),
        ("Градиентный метод", lambda: gradient_descent(A, b)),
        ("Минимальные невязки", lambda: minimal_residual(A, b)),
        ("Сопряжённые градиенты (CG)", lambda: conjugate_gradients(A, b)),
        ("BiCGSTAB", lambda: bicgstab(A, b)),
    ]

    results = {
        "Гаусс с выбором главного элемента": (x_gauss, [], True),
        "LU-разложение с выбором главного элемента": (x_lu, [], True),
    }
    histories = {}

    for name, method in method_functions:
        print(f"Выполняется метод: {name} ...")
        x, history, converged = method()
        results[name] = (x, history, converged)
        histories[name] = history

    # Печать обязательных невязок методов Гаусса и Зейделя.
    x_seidel = results["Гаусс — Зейдель"][0]
    residual_gauss = residual_norm(A, x_gauss, b)
    residual_seidel = residual_norm(A, x_seidel, b)

    print()
    print("ОБЯЗАТЕЛЬНЫЕ РЕЗУЛЬТАТЫ II.10.5")
    print(f"Невязка метода Гаусса:       ||b-Ax_G||_2 = {residual_gauss:.12e}")
    print(f"Невязка метода Зейделя:      ||b-Ax_Z||_2 = {residual_seidel:.12e}")
    print(f"Итераций метода Зейделя: {len(histories['Гаусс — Зейдель']) - 1}")
    print(f"Условие останова: ||b-Ax_k||_2 <= {tol_abs:.12e}")
    print()

    # Общая сводная таблица.
    print("СВОДНАЯ ТАБЛИЦА")
    print(f"{'Метод':43s} {'Итерации':>9s} {'Невязка':>14s} {'||x-x_G||2':>14s} {'Статус':>12s}")
    print("-" * 100)

    summary_path = OUTPUT_DIR / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow([
            "Метод", "Итерации", "Норма невязки ||b-Ax||2",
            "Отклонение от решения Гаусса ||x-x_G||2", "Сходимость"
        ])

        for name, (x, history, converged) in results.items():
            rn = residual_norm(A, x, b)
            iterations = len(history) - 1 if history else "—"
            difference = float(np.linalg.norm(x - x_gauss, ord=2))
            status = "сошёлся" if converged else "не сошёлся"
            print(f"{name:43.43s} {str(iterations):>9s} {rn:14.5e} {difference:14.5e} {status:>12s}")
            writer.writerow([name, iterations, f"{rn:.12e}",
                             f"{difference:.12e}", status])

    # Сохранение основных данных и решения.
    np.savetxt(OUTPUT_DIR / "matrix_A.csv", A, delimiter=";", fmt="%.12e")
    np.savetxt(OUTPUT_DIR / "vector_b.csv", b, delimiter=";", fmt="%.12e")
    np.savetxt(OUTPUT_DIR / "solution_gauss.csv", x_gauss, delimiter=";", fmt="%.12e")
    np.savetxt(OUTPUT_DIR / "solution_gauss_seidel.csv", x_seidel, delimiter=";", fmt="%.12e")

    save_residual_plot(histories, OUTPUT_DIR)
    save_gauss_seidel_plot(histories["Гаусс — Зейдель"], OUTPUT_DIR)

    print()
    print(f"Все результаты сохранены в папке: {OUTPUT_DIR.resolve()}")
    print("Графики: 01_residuals_all_methods.png и 02_gauss_seidel.png")
    print("Таблица: summary.csv")


if __name__ == "__main__":
    main()
