"""
params.py — Cosserat rod material and geometry parameters.
"""
import numpy as np


class RodParams:
    E:  float = 1e4     # Young's modulus  [Pa]
    G:  float = 1e4     # Shear modulus    [Pa]
    r:  float = 0.025   # Cross-section radius [m]
    Ix: float = 1e-4    # Second moment of area x [m^4]
    Iy: float = 1e-4    # Second moment of area y [m^4]

    A = np.pi * r**2
    J = Ix + Iy

    # Stiffness matrices
    Krot = np.diag([E * Ix, E * Iy, G * J])       # bending / torsion
    Ktra = np.diag([G,      G * A,  E * A])        # shear   / axial

    # Reference strain: straight, inextensible rod
    xi0 = np.array([0., 0., 0., 0., 0., 1.])
