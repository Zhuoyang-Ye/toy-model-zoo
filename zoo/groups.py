"""Finite groups for the zoo: the symmetric group S_n with its multiplication table,
inverses, conjugacy classes (cycle types) and, for S_5, the character table.

Convention: elements are permutations of range(n) stored as tuples, and the
product a*b is composition "b first, then a": (a*b)(i) = a[b[i]].
"""
import itertools
import numpy as np


def symmetric_group(n):
    elems = list(itertools.permutations(range(n)))
    index = {g: i for i, g in enumerate(elems)}
    N = len(elems)
    mul = np.empty((N, N), dtype=np.int64)
    for i, a in enumerate(elems):
        for j, b in enumerate(elems):
            mul[i, j] = index[tuple(a[b[k]] for k in range(n))]
    identity = index[tuple(range(n))]
    inv = np.array([int(np.where(mul[i] == identity)[0][0]) for i in range(N)])
    return elems, mul, inv, identity


def cycle_type(perm):
    seen, lengths = set(), []
    for start in range(len(perm)):
        if start in seen:
            continue
        L, k = 0, start
        while k not in seen:
            seen.add(k)
            k = perm[k]
            L += 1
        lengths.append(L)
    return tuple(sorted(lengths, reverse=True))


# Character table of S_5. Columns are cycle types; rows are irreducible representations,
# named by their partition, with their dimension.
S5_CLASSES = [(1, 1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1), (3, 1, 1), (3, 2), (4, 1), (5,)]
S5_IRREPS = [
    # name, dimension, characters on S5_CLASSES
    ("trivial", 1, [1, 1, 1, 1, 1, 1, 1]),
    ("sign", 1, [1, -1, 1, 1, -1, -1, 1]),
    ("standard", 4, [4, 2, 0, 1, -1, 0, -1]),
    ("standard x sign", 4, [4, -2, 0, 1, 1, 0, -1]),
    ("5d (3,2)", 5, [5, 1, 1, -1, 1, -1, 0]),
    ("5d (2,2,1)", 5, [5, -1, 1, -1, -1, 1, 0]),
    ("6d (3,1,1)", 6, [6, 0, -2, 0, 0, 0, 1]),
]


def s5_characters(elems):
    """chi[r, g] for every irrep r and group element g; checked for orthonormality."""
    cls = [S5_CLASSES.index(cycle_type(g)) for g in elems]
    chi = np.array([[row[c] for c in cls] for _, _, row in S5_IRREPS], dtype=float)
    gram = chi @ chi.T / len(elems)
    assert np.allclose(gram, np.eye(len(S5_IRREPS))), "character table is not orthonormal"
    return chi


def isotypic_projectors(chi, dims, mul, inv):
    """P[r] is the |G| x |G| projector onto the r-isotypic part of functions on G:
    (P_r f)(x) = (d_r / |G|) * sum_y chi_r(x y^-1) f(y). Sum over r is the identity."""
    N = mul.shape[0]
    x_yinv = mul[np.arange(N)[:, None], inv[None, :]]  # index of x * y^-1
    P = np.stack([(d / N) * chi[r][x_yinv] for r, d in enumerate(dims)])
    assert np.allclose(P.sum(0), np.eye(N), atol=1e-8)
    return P
