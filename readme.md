# Lambda Dispatch

Course project for **Planning and Management of Energy Systems**, December 2020. Later translated to python+scipy in 2026.

Lambda Dispatch solves the economic dispatch of thermal power plants. 
The problem is a convex quadratic program: minimize the fuel cost of N generating units, subject to a linear equality constraint (supply equals demand) and box constraints (the minimum and maximum limits of each unit). 
The solver is Sequential Quadratic Programming (SQP). The KKT conditions give the optimal dispatch, and the Lagrange multiplier λ gives the system marginal cost.

The full operating cost of N thermal units is a **single vectorized lambda (anonymous) function**, with no loops:

```matlab
F = @(P) sum(sum(H'.*C.*[ones(1,n); P; P.^2]));      % MATLAB
```
```python
F = lambda P: np.sum(H.T * C * np.vstack([np.ones(n), P, P**2]))   # Python
```

The heat-rate coefficients, fuel costs and the vector $(1, P, P^2)$ are combined with element-wise matrix operations and summed in one expression, with no loops.
The cost is O(N), and the arithmetic runs in the optimized array code of MATLAB and NumPy, so the same line scales from 3 units to thousands.

> The MATLAB code and its comments are in Portuguese.

---

## Objective

Develop an algorithm in MATLAB to solve the economic dispatch of thermal power systems of order N. The algorithm must compute the optimal power levels of N thermal units to supply a load PD.

## Requirements

The user provides to the system:

**Input data**

- Order of the system (number of units)
- Power demand of the load (PD)
- Power of the N thermal units (minimum and maximum power)
- Heat input of each generating unit (H). The inputs are the coefficients a, b and c of the equation: $H = aP^2 + bP + c$
- The cost f of heat production (fuel cost) of each unit

**Output data**

- The power level of each generating unit, inside its limits (between minimum and maximum power), for the optimal dispatch that supplies the load
- Incremental (marginal) cost of each generating unit at the optimum
- System marginal cost
- Total operating cost of the system at the optimum

## Development

First, I tried to solve the partial derivative equations of the Lagrangian function algebraically, and then to implement them as a matrix system solved with the MATLAB linear algebra tools. This method worked well when there were no generation limits, but it did not make it easy to implement optimization techniques with generation constraints. For this reason, I chose the MATLAB function `fmincon`, which only needs the objective function, its constraints, and the minimum and maximum limits to solve the problem. The documentation of this function is available [on this site](https://www.mathworks.com/help/optim/ug/fmincon.html).

With this code, I was able to solve the minimization of the cost function, with the main constraint of the power required by the load and also the generation limits.

The problem is:

$$
\min \sum_{i=1}^{N} f_i \left( a_i P_i^2 + b_i P_i + c_i \right)
\quad \text{subject to} \quad
\sum_{i=1}^{N} P_i = P_D, \quad P_i^{\min} \le P_i \le P_i^{\max}
$$

The cost function uses the vector/matrix structure of MATLAB. The unknowns are $(1, P, P^2)$ and the multiplying coefficients are `H'.*C`. The sum of all elements of the matrix in both directions gives the total cost:

```matlab
F = @(P) sum(sum(H'.*C.*[ones(1,n); P; P.^2]));
```

## Usage

Open MATLAB in the project folder and run:

```matlab
lambda_dispatch
```

The data are at the start of the file `lambda_dispatch.m` (section `DADOS`). The matrix `H` has one row per unit, with the columns in the order `[c, b, a]`. The script requires the Optimization Toolbox (function `fmincon`).

### Python version

`lambda_dispatch.py` solves the same problem with NumPy and SciPy (`scipy.optimize.minimize`, method SLSQP). It has the same structure and gives the same results:

```bash
pip install numpy scipy
python lambda_dispatch.py
```

## Results

For the project data (3 units, PD = 850 MW):

| Unit | Pmin [MW] | Optimal P [MW] | Pmax [MW] | Incremental cost [$/MWh] |
|:---:|---:|---:|---:|---:|
| 1 | 150 | **600.00** | 600 | 8.0136 |
| 2 | 100 | **186.94** | 400 | 8.5753 |
| 3 | 50 | **63.06** | 200 | 8.5753 |

- **System marginal cost:** λ = 8.5753 $/MWh
- **Total operating cost:** 7252.03 $/h

Unit 1 has the cheapest fuel, so it stays at its maximum limit, with an incremental cost lower than λ. Units 2 and 3 share the rest of the load with the same incremental cost, which is equal to the system marginal cost.
