"""pkg/math oracle (f32 geometry and linear algebra), checked against mpmath / Fraction."""
import math, random
from common import *
from common import _round_fraction_bits
from elem import Fmt

F = Fmt("f32")

def hb(x):
    return format(b32(x), "08x")

def bits_of_list(xs):
    return " ".join(hb(x) for x in xs)

def cols_of_mat(M):
    """M is list of rows -> column-major flat list."""
    n = len(M)
    return [M[r][c] for c in range(n) for r in range(n)]

def parse_bits(out):
    t = out.split()
    if not t or t[0] != "ok":
        return None, out
    return t[1:], out

def to_f(tok):
    return f32(int(tok, 16))

def mpv(x):
    return mpf(x)

def ulp_of(got_bits, exact_mp):
    want = rnd32(exact_mp)
    return ulp32(got_bits, want), want

def rnd_f32_mp(x):
    return f32(rnd32(x))

# ---------- matrix helpers in mpmath ----------
def mat_from_cols_bits(toks, n):
    cols = []
    k = 0
    for c in range(n):
        cols.append([f32(int(toks[k + r], 16)) for r in range(n)])
        k += n
    return [[cols[c][r] for c in range(n)] for r in range(n)]

def mm(A, B):
    n = len(A)
    return [[sum((A[i][k] * B[k][j] for k in range(n)), mpf(0)) for j in range(n)] for i in range(n)]

def det_mp(M):
    return mpmath.det(mpmath.matrix([[mpv(x) for x in row] for row in M]))

def inv_mp(M):
    try:
        return mpmath.inverse(mpmath.matrix([[mpv(x) for x in row] for row in M]))
    except Exception:
        return None

def frob(M):
    return mpmath.sqrt(sum((M[i, j] ** 2 for i in range(M.rows) for j in range(M.cols)), mpf(0)))

def rand_f32(rng, lo=-2, hi=2):
    return r32(rng.uniform(-1, 1) * 2.0 ** rng.randint(lo, hi))
