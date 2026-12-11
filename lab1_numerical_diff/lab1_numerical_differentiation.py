import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Точка в которой вычисляем производную
X0 = 1.0

N_VALUES = np.arange(1, 22)
H_VALUES = 2.0 / (2.0 ** N_VALUES)


def get_functions():
    return [
        (r"$\sin(x^2)$",
         lambda x: np.sin(x**2),
         lambda x: 2.0 * x * np.cos(x**2)),
        (r"$\cos(\sin x)$",
         lambda x: np.cos(np.sin(x)),
         lambda x: -np.cos(x) * np.sin(np.sin(x))),
        (r"$\exp(\sin(\cos x))$",
         lambda x: np.exp(np.sin(np.cos(x))),
         lambda x: -np.exp(np.sin(np.cos(x))) * np.sin(x) * np.cos(np.cos(x))),
        (r"$\ln(x+3)$",
         lambda x: np.log(x + 3.0),
         lambda x: 1.0 / (x + 3.0)),
        (r"$(x+3)^{0.5}$",
         lambda x: np.sqrt(x + 3.0),
         lambda x: 1.0 / (2.0 * np.sqrt(x + 3.0))),
    ]


def numerical_derivatives(f, x, h):
    d1 = (f(x + h) - f(x)) / h
    d2 = (f(x) - f(x - h)) / h
    d3 = (f(x + h) - f(x - h)) / (2.0 * h)
    d4 = (
        (4.0 / 3.0) * (f(x + h) - f(x - h)) / (2.0 * h)
        - (1.0 / 3.0) * (f(x + 2.0 * h) - f(x - 2.0 * h)) / (4.0 * h)
    )
    d5 = (
        (3.0 / 2.0) * (f(x + h) - f(x - h)) / (2.0 * h)
        - (3.0 / 5.0) * (f(x + 2.0 * h) - f(x - 2.0 * h)) / (4.0 * h)
        + (1.0 / 10.0) * (f(x + 3.0 * h) - f(x - 3.0 * h)) / (6.0 * h)
    )
    return [d1, d2, d3, d4, d5]


def main():
    method_names = [
        "1. Forward difference",
        "2. Backward difference",
        "3. Central difference",
        "4. Formula 4",
        "5. Formula 5",
    ]
    output_dir = Path("results_lab1")
    output_dir.mkdir(exist_ok=True)

    for idx, (name, f, df) in enumerate(get_functions(), start=1):
        exact = df(X0)
        approximations = numerical_derivatives(f, X0, H_VALUES)
        errors = [np.abs(values - exact) for values in approximations]

        fig, ax = plt.subplots(figsize=(9, 6))
        for method_name, error in zip(method_names, errors):
            ax.loglog(
                H_VALUES,
                np.maximum(error, np.finfo(float).tiny),
                marker="o",
                markersize=3,
                linewidth=1.5,
                label=method_name,
            )
        ax.set_xlabel(r"Step $h_n=2/2^n$")
        ax.set_ylabel(r"Absolute error $|D_h f(x_0)-f'(x_0)|$")
        ax.set_title(f"Absolute differentiation error: {name}, x₀={X0:g}")
        ax.grid(True, which="both", linestyle=":")
        ax.legend(fontsize=8)
        ax.invert_xaxis()
        fig.tight_layout()
        fig.savefig(output_dir / f"function_{idx}.png", dpi=180)
        plt.show()

        print(f"\\n{name}; x0={X0:g}; exact derivative={exact:.16e}")
        print(" n        h             " + "    ".join(f"D{i}" for i in range(1, 6)))
        for n, h, row in zip(N_VALUES, H_VALUES, zip(*approximations)):
            print(f"{n:2d}  {h:.7e}  " + "  ".join(f"{v:.9e}" for v in row))
        for method_name, error in zip(method_names, errors):
            j = int(np.argmin(error))
            print(f"{method_name}: min error={error[j]:.4e} at h={H_VALUES[j]:.4e}")

    print(f"\\nGraphs are saved at: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
