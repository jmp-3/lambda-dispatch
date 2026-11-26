"""
ECONOMIC DISPATCH OF THERMAL POWER PLANTS (Python / NumPy / SciPy version)
Original MATLAB version: Dec, 14th, 2020
Translation to python: Nov, 26th, 2026

"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

# =========== DATA ===============
Pmax = np.array([600, 400, 200], dtype=float)  # [MW]
Pmin = np.array([150, 100, 50], dtype=float)   # [MW]
H = np.array([[510, 7.20, 0.00142],            # [c, b, a] of H = a*P^2 + b*P + c  [MBtu/h]
              [310, 7.85, 0.00194],
              [78,  7.97, 0.0048]])
C = np.array([0.9, 1, 1])                      # Fuel cost f [$/MBtu]

Pl = 850.0                                     # Load demand PD [MW]
n = len(Pmin)                                  # Order of the system

# ========== CALCULATIONS =============
if not Pmin.sum() <= Pl <= Pmax.sum():
    raise ValueError(f"Infeasible: PD = {Pl} MW must be between "
                     f"sum(Pmin) = {Pmin.sum()} and sum(Pmax) = {Pmax.sum()} MW")

# ------ Limits and constraints of the optimization ----------
# Load constraint Aeq @ P = Beq: the sum of all unit powers equals the load.
Aeq = np.ones((1, n))
Beq = Pl
restricao = LinearConstraint(Aeq, Beq, Beq)

# Generation limits: lb <= P <= ub
limites = Bounds(Pmin, Pmax)

# ------ Objective function ----------
# Same vector/matrix trick as the MATLAB version: the unknowns are (1, P, P^2)
# and the multiplying coefficients are H' .* C. The sum of all elements of the
# matrix gives the total cost.
F = lambda P: np.sum(H.T * C * np.vstack([np.ones(n), P, P**2]))

def custo_incremental(P):
    # dF_i/dP_i = f_i * (b_i + 2*a_i*P_i), also the gradient of F
    return C * (H[:, 1] + 2 * H[:, 2] * P)

# ------ Optimization ----------
# Initial point inside the limits: each unit starts at Pmin and the rest of the
# load is divided in proportion to (Pmax - Pmin).
X0 = Pmin + (Pl - Pmin.sum()) * (Pmax - Pmin) / (Pmax - Pmin).sum()

res = minimize(F, X0, jac=custo_incremental, method="SLSQP",
               bounds=limites, constraints=[restricao],
               options={"ftol": 1e-12, "maxiter": 500})
if not res.success:
    raise RuntimeError(f"Optimization did not converge: {res.message}")

# ====== PROGRAM OUTPUTS ========
P = res.x                                      # Power of each generating unit
custo_inc = custo_incremental(P)
custo_total = res.fun

# System marginal cost (lambda): at the optimum, every unit that is not at a
# limit has incremental cost equal to lambda.
livre = (P > Pmin + 1e-6) & (P < Pmax - 1e-6)
custo_marginal = custo_inc[livre].mean() if livre.any() else float("nan")

print("ECONOMIC DISPATCH OF THERMAL POWER PLANTS")
print("-" * 66)
print(f"{'Unit':>5} {'Pmin':>9} {'Optimal P':>10} {'Pmax':>9} {'Incr. cost':>12}   Status")
print(f"{'':>5} {'[MW]':>9} {'[MW]':>10} {'[MW]':>9} {'[$/MWh]':>12}")
for i in range(n):
    status = ("at maximum limit" if np.isclose(P[i], Pmax[i]) else
              "at minimum limit" if np.isclose(P[i], Pmin[i]) else "free")
    print(f"{i + 1:>5} {Pmin[i]:>9.2f} {P[i]:>10.2f} {Pmax[i]:>9.2f} "
          f"{custo_inc[i]:>12.4f}   {status}")
print("-" * 66)
print(f"Total generated power  : {P.sum():10.2f} MW")
print(f"System marginal cost   : {custo_marginal:10.4f} $/MWh")
print(f"Total operating cost   : {custo_total:10.2f} $/h")
