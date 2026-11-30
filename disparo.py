"""Método de disparo con Runge–Kutta de cuarto orden (RK4).

    u''(x) + (1 + x²) u(x) = -1,  x en [-1, 1]
    u(-1) = u(1) = 0

Se resuelven dos problemas de valor inicial:
    v'' + (1 + x²)v = -1,  v(-1) = 0, v'(-1) = 0
    w'' + (1 + x²)w =  0,  w(-1) = 0, w'(-1) = 1

La solución es u = v + s*w, con s = -v(1)/w(1).
Se representan las soluciones, se estudia la convergencia y se guardan resultados.
"""

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# 1. Sistemas diferenciales para v y w
# -----------------------------------------------------------------------------
def f_v(x, y):
    """Sistema de primer orden para v: y = [v, v']."""
    v, vp = y
    return np.array([vp, -(1.0 + x**2) * v - 1.0], dtype=float)


def f_w(x, y):
    """Sistema de primer orden para w: y = [w, w']."""
    w, wp = y
    return np.array([wp, -(1.0 + x**2) * w], dtype=float)


# -----------------------------------------------------------------------------
# 2. Integrador RK4
# -----------------------------------------------------------------------------
def rk4_step(fun, x, y, h):
    """Realiza un paso del método de Runge–Kutta de cuarto orden."""
    k1 = fun(x, y)
    k2 = fun(x + 0.5 * h, y + 0.5 * h * k1)
    k3 = fun(x + 0.5 * h, y + 0.5 * h * k2)
    k4 = fun(x + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# -----------------------------------------------------------------------------
# 3. Integración y reconstrucción de la solución
# -----------------------------------------------------------------------------
def integrate_v_w(N):
    """Integra v y w, y devuelve x, U, V, W y el parámetro s."""
    a, b = -1.0, 1.0
    h = (b - a) / N
    x = np.linspace(a, b, N + 1)

    yv = np.array([0.0, 0.0], dtype=float)
    yw = np.array([0.0, 1.0], dtype=float)

    V = np.zeros(N + 1, dtype=float)
    Vp = np.zeros(N + 1, dtype=float)
    W = np.zeros(N + 1, dtype=float)
    Wp = np.zeros(N + 1, dtype=float)

    V[0], Vp[0] = yv
    W[0], Wp[0] = yw

    xx = a
    for i in range(N):
        yv = rk4_step(f_v, xx, yv, h)
        yw = rk4_step(f_w, xx, yw, h)
        xx = xx + h
        V[i + 1], Vp[i + 1] = yv
        W[i + 1], Wp[i + 1] = yw

    if abs(W[-1]) < 1e-14:
        raise RuntimeError("w(1) ~ 0: problema mal condicionado para el disparo.")

    s = -V[-1] / W[-1]
    U = V + s * W
    return x, U, V, W, s


# -----------------------------------------------------------------------------
# 4. Cálculo de errores
# -----------------------------------------------------------------------------
def restrict_reference(U_ref, N_ref, N):
    """Restringe la malla fina a una gruesa, con N divisor de N_ref."""
    if N_ref % N != 0:
        raise ValueError("N_ref debe ser múltiplo de N para evitar interpolación.")
    step = N_ref // N
    return U_ref[::step]


def l2_error(U_coarse, U_ref_restr):
    """Calcula la norma 2 discreta de la diferencia entre soluciones."""
    return np.linalg.norm(U_coarse - U_ref_restr, ord=2)


# -----------------------------------------------------------------------------
# 5. Ejecución: resultados, figuras, errores y CSV
# -----------------------------------------------------------------------------
def main():
    Ns = [20, 40, 80, 160, 320]
    solutions = {}

    print("Integrando con RK4 (método de disparo)...")
    for N in Ns:
        x, U, V, W, s = integrate_v_w(N)
        solutions[N] = {"x": x, "U": U, "s": s}

        bc_left = U[0]
        bc_right = U[-1]
        print(
            f"  N={N:>4}  s={s:+.8e}   "
            f"u(-1)={bc_left:+.3e}   u(1)={bc_right:+.3e}"
        )

    # Soluciones para N=20 y N=320, tanto en pantalla como en PNG
    for N in [20, 320]:
        x = solutions[N]["x"]
        U = solutions[N]["U"]
        plt.figure()
        plt.plot(x, U)
        plt.title(f"u(x) por disparo RK4 (N={N})")
        plt.xlabel("x")
        plt.ylabel("u(x)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"u_N{N}.png", dpi=150)
        plt.show()

    # Comparación con la malla de referencia N_ref=320
    N_ref = 320
    x_ref = solutions[N_ref]["x"]
    U_ref = solutions[N_ref]["U"]

    rows = []
    for N in [20, 40, 80, 160]:
        U_coarse = solutions[N]["U"]
        U_ref_restr = restrict_reference(U_ref, N_ref=N_ref, N=N)
        err = l2_error(U_coarse, U_ref_restr)
        h = 2.0 / N
        rows.append((N, h, err))

    print("\nErrores y orden observado (referencia N_ref=320):")
    print("   N      h         E(N)           p(obs)")
    p_prev = None
    for i, (N, h, E) in enumerate(rows):
        if i == 0:
            print(f"{N:5d}  {h:6.4f}  {E: .8e}     {'-':>6}")
        else:
            E_prev = rows[i - 1][2]
            p = np.log(E_prev / E) / np.log(2.0)
            print(f"{N:5d}  {h:6.4f}  {E: .8e}     {p:6.3f}")
            p_prev = p

    # CSV con los valores de error y orden observado
    csv_lines = ["N,h,E,p_obs"]
    csv_lines.append(f"{rows[0][0]},{rows[0][1]:.10f},{rows[0][2]:.16e},")
    for i in range(1, len(rows)):
        N, h, E = rows[i]
        E_prev = rows[i - 1][2]
        p = np.log(E_prev / E) / np.log(2.0)
        csv_lines.append(f"{N},{h:.10f},{E:.16e},{p:.10f}")

    with open("errors_rk4_shooting.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(csv_lines))

    print("\nFicheros guardados:")
    print("  - u_N20.png")
    print("  - u_N320.png")
    print("  - errors_rk4_shooting.csv")


if __name__ == "__main__":
    main()
