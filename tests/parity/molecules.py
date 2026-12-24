"""Molecules for the parity cases (Å; pure data, no imports).

Starting structures, not optimized ones: both sides run at the same geometry.
"""

from __future__ import annotations

WATER = (
    ("O", (0.0, 0.0, 0.1173)),
    ("H", (0.0, 0.7572, -0.4692)),
    ("H", (0.0, -0.7572, -0.4692)),
)
AMMONIA = (
    ("N", (0.0, 0.0, 0.1162)),
    ("H", (0.0, 0.9377, -0.2712)),
    ("H", (0.8121, -0.4689, -0.2712)),
    ("H", (-0.8121, -0.4689, -0.2712)),
)
FORMALDEHYDE = (
    ("C", (0.0, 0.0, -0.5296)),
    ("O", (0.0, 0.0, 0.6762)),
    ("H", (0.0, 0.9377, -1.1157)),
    ("H", (0.0, -0.9377, -1.1157)),
)
# Acetic acid: a few more atoms and two kinds of oxygen for the xTB cases.
ACETIC_ACID = (
    ("C", (-1.3916, -0.0897, 0.0000)),
    ("C", (0.0918, 0.1209, 0.0000)),
    ("O", (0.6305, 1.2087, 0.0000)),
    ("O", (0.7813, -1.0371, 0.0000)),
    ("H", (1.7139, -0.7656, 0.0000)),
    ("H", (-1.8916, 0.8803, 0.0000)),
    ("H", (-1.6811, -0.6649, 0.8834)),
    ("H", (-1.6811, -0.6649, -0.8834)),
)

#: Rotational symmetry numbers (textbook values, from the point group).
SIGMA = {"WATER": 2, "AMMONIA": 3, "FORMALDEHYDE": 2, "ACETIC_ACID": 1}


def split(mol):
    """``(atoms, coords)`` lists from one of the tuples above."""
    return [a for a, _ in mol], [list(c) for _, c in mol]
