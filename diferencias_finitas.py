"""Resolución de un problema de contorno mediante diferencias finitas.

    -u''(x) = (1 + x**2) u(x) + 1,  x en [-1, 1]
    u(-1) = u(1) = 0

El sistema tridiagonal se resuelve con el algoritmo de Thomas.
Se guardan la solución, su representación gráfica y el estudio de convergencia.
"""

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# 1. Construcción del sistema tridiagonal A u = d
# -----------------------------------------------------------------------------
def assemble_system(N):
    """Construye (a, b, c) y d para la discretización del problema.

    -u_(i-1) + [2 - h²(1 + x_i²)]u_i - u_(i+1) = h².
    """
    h = 2.0 / (N + 1)
    i = np.arange(1, N + 1)
    x = -1.0 + i * h

    a = -np.ones(N - 1)
    b = 2.0 - h**2 * (1.0 + x**2)
    c = -np.ones(N - 1)
    d = h**2 * np.ones(N)

    return x, a, b, c, d


# -----------------------------------------------------------------------------
# 2. Algoritmo de Thomas
# -----------------------------------------------------------------------------
def thomas_tridiagonal(a, b, c, d):
    """Resuelve el sistema tridiagonal A u = d por el método de Thomas."""
    n = len(b)
    a = a.astype(float).copy()
    b = b.astype(float).copy()
    c = c.astype(float).copy()
    d = d.astype(float).copy()

    # Eliminación hacia adelante
    for i in range(1, n):
        w = a[i - 1] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]

    # Sustitución hacia atrás
    x = np.empty(n, dtype=float)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]

    return x


# -----------------------------------------------------------------------------
# 3. Solución del problema con condiciones de contorno
# -----------------------------------------------------------------------------
def solve_u(N):
    """Devuelve nodos y solución, incluyendo u(-1) = u(1) = 0."""
    x, a, b, c, d = assemble_system(N)
    u_interior = thomas_tridiagonal(a, b, c, d)

    x_full = np.concatenate(([-1.0], x, [1.0]))
    u_full = np.concatenate(([0.0], u_interior, [0.0]))
    return x_full, u_full


# -----------------------------------------------------------------------------
# 4. Convergencia con mallas anidadas
# -----------------------------------------------------------------------------
def convergence_study_nested(N_values):
    """Compara soluciones sobre mallas con N_siguiente + 1 = 2(N + 1)."""
    results = []
    solutions = {}

    for N in N_values:
        x, u = solve_u(N)
        solutions[N] = (x, u)

    for i in range(len(N_values) - 1):
        N_coarse = N_values[i]
        N_fine = N_values[i + 1]
        x_c, u_c = solutions[N_coarse]
        x_f, u_f = solutions[N_fine]

        u_f_sub = u_f[::2]
        h = 2.0 / (N_coarse + 1)
        error = np.sqrt(np.mean((u_c - u_f_sub) ** 2))
        results.append((N_coarse, h, error))

    orders = []
    for i in range(len(results) - 1):
        E1 = results[i][2]
        E2 = results[i + 1][2]
        p = np.log(E1 / E2) / np.log(2)
        orders.append(p)

    print("\nEstudio de convergencia (mallas anidadas):")
    print(" N\t     h\t\t  Error L2\tOrden p")
    for i, (N, h, E) in enumerate(results):
        p = orders[i] if i < len(orders) else "-"
        print(f"{N:4d}\t {h: .5f}\t {E: .5e}\t {p}")


# -----------------------------------------------------------------------------
# 5. Ejecución: resultados, CSV, figura y convergencia
# -----------------------------------------------------------------------------
def main():
    N = 319
    x, u = solve_u(N)

    print("Resultados numéricos de u(x):\n")
    for xi, ui in zip(x, u):
        print(f"x = {xi: .5f},  u = {ui: .6f}")

    np.savetxt(
        "u_discreto.csv",
        np.column_stack((x, u)),
        delimiter=",",
        header="x,u",
        comments="",
    )
    print("\nArchivo 'u_discreto.csv' guardado correctamente.")

    plt.figure()
    plt.plot(x, u, "o-", label=f"Solución numérica (N={N})")
    plt.xlabel("x")
    plt.ylabel("u(x)")
    plt.title("Solución numérica por diferencias finitas")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"u_DF_N{N}.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    N_values = [9, 19, 39, 79, 159, 319]
    convergence_study_nested(N_values)


if __name__ == "__main__":
    main()
