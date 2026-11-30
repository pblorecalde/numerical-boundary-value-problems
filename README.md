# Numerical Solution of a Boundary Value Problem

**Python · Finite Differences · Shooting Method · Runge–Kutta (RK4)**

This project concerns the numerical solution of a second-order boundary value problem describing the bending moment of a thin horizontal beam under a uniform vertical load and axial compression. The beam is hinged at both ends, and its bending stiffness varies along its length.

I solved the same problem using two methods: finite differences and shooting. The aim was to obtain the numerical solution and study how the error changes as the mesh is refined.

## Problem formulation

The bending moment $M(\varepsilon)$ is governed by

$$
\frac{d^2M}{d\varepsilon^2}+\frac{P}{J(\varepsilon)}M=-p_0,
\qquad
J(\varepsilon)=\frac{Pl^2}{1+(\varepsilon/l)^2},
\qquad
M(-l)=M(l)=0.
$$

Here, $P$ is the axial compressive force, $p_0$ is the uniform transverse load, and $J(\varepsilon)$ is the position-dependent bending stiffness. The hinged supports impose zero bending moment at both ends.

Using the dimensionless variables $x=\varepsilon/l$ and $M(\varepsilon)=p_0l^2u(x)$, the problem becomes

$$
\boxed{u''(x)+(1+x^2)u(x)=-1,\quad -1\leq x\leq 1,\quad u(-1)=u(1)=0.}
$$

Both Python programs solve this dimensionless equation.

## Numerical methods

### Finite differences

I divided $[-1,1]$ into $N+1$ equal subintervals and approximated the second derivative using central differences. For the interior nodes, the resulting system is

$$
-u_{i-1}+\left[2-h^2(1+x_i^2)\right]u_i-u_{i+1}=h^2,
\qquad h=\frac{2}{N+1}.
$$

The coefficient matrix is tridiagonal. I implemented the **Thomas algorithm** to solve the system through forward elimination and back substitution, without constructing a dense matrix.

For convergence, I used nested meshes with $N=9,19,39,79,159,319$ interior nodes. This choice allows consecutive solutions to be compared at coincident nodes, without interpolation. The code estimates the error using the root mean square of the differences between the coarse-grid solution and the next finer solution restricted to the same nodes.

![Finite difference solution for N=319](figures/u_DF_N319.png)

### Shooting method

The shooting method transforms the boundary value problem into two initial value problems. Since the differential equation is linear, I used

$$
u(x)=v(x)+sw(x),
$$

with

$$
\begin{aligned}
v''+(1+x^2)v&=-1, &v(-1)&=0, &v'(-1)&=0,\\
w''+(1+x^2)w&=0, &w(-1)&=0, &w'(-1)&=1.
\end{aligned}
$$

The condition at the right endpoint gives the shooting parameter

$$
s=-\frac{v(1)}{w(1)}.
$$

I rewrote both equations as first-order systems and implemented a **fourth-order Runge–Kutta (RK4)** integrator to obtain $v$ and $w$. Their combination gives the approximate solution satisfying the boundary conditions.

For the convergence study, I calculated the solutions with $N=20,40,80,160$ steps and compared them at common nodes with a numerical reference computed using $N=320$ steps.

![Shooting method solution for N=320](figures/u_N320.png)

## Results

Both methods give the same qualitative solution and approach one another as the discretization is refined.

| Method | Expected order | Observed order in the final refinement |
| --- | ---: | ---: |
| Central finite differences | $2$ | $1.995$ |
| Shooting with RK4 | $4$ | $3.586$ |

The finite difference results are consistent with second-order convergence. In the shooting method, the observed order is lower than four in this study because the reference solution also has a finite step size. The error values are **not directly comparable between the two programs**: finite differences uses a root mean square difference between consecutive meshes, whereas shooting uses the discrete Euclidean norm relative to the 320-step reference.

The finite difference approach leads directly to a tridiagonal system that can be solved efficiently with Thomas' algorithm. The shooting method instead solves initial value problems and achieves higher theoretical accuracy with RK4 for this smooth problem.

## Files and execution

| File | Contents |
| --- | --- |
| `diferencias_finitas.py` | Finite difference discretization, Thomas algorithm, solution and convergence study |
| `disparo.py` | Shooting method, RK4 integrator, numerical solutions and error estimates |
| `figures/` | Plots generated from the numerical results |
| `requirements.txt` | Python dependencies |

The programs use **Python, NumPy and Matplotlib**. Both numerical algorithms are implemented explicitly in the source code.

Install the dependencies and run the scripts from the project folder:

```bash
python -m pip install -r requirements.txt
python diferencias_finitas.py
python disparo.py
```

The finite difference program prints the solution and convergence table, and saves `u_discreto.csv` and `u_DF_N319.png`. The shooting program prints the shooting parameters and error table, and saves `u_N20.png`, `u_N320.png` and `errors_rk4_shooting.csv`.

## About this work

This project was developed for **Assignment 1 of Advanced Numerical Methods** during my coursework in the **Master's programme in Advanced Physics at UNED (2025–2026)**. The source files have been reorganised for readability, keeping the original methods and numerical results.

**Pablo Recalde Rodríguez**
