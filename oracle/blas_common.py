"""pkg/blas oracle: Netlib xblat style sweeps, testBLAS corner cases, nrm2 scaling,
grading-the-BLAS extreme-scale GEMM, and validation error variants.

Ground truth uses fractions.Fraction (exact) and mpmath. Blood is driven through bin/driver."""
import math, random
from common import *
from common import _round_fraction_bits

U = {"s": Fraction(1, 2 ** 24), "d": Fraction(1, 2 ** 53)}
TINY = {"s": Fraction(1, 2 ** 149), "d": Fraction(1, 2 ** 1074)}

def fb(kind, x):
    return b32(x) if kind == "s" else b64(x)

def fv(kind, bits):
    return f32(bits) if kind == "s" else f64(bits)

def fh(kind, bits):
    return format(bits, "08x" if kind == "s" else "016x")

def fr(kind, bits):
    v = fv(kind, bits)
    if math.isnan(v) or math.isinf(v):
        return None
    return Fraction(v)

def rnd(kind, exact):
    if kind == "s":
        return _round_fraction_bits(exact, 24, -126, 127, 8)
    return _round_fraction_bits(exact, 53, -1022, 1023, 11)

def gamma(kind, k):
    ku = k * U[kind]
    if ku >= 1:
        return Fraction(1)
    return ku / (1 - ku)

def isnan_b(kind, bits):
    return (bits & 0x7FFFFFFF) > 0x7F800000 if kind == "s" else (bits & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000

def isinf_b(kind, bits):
    return (bits & 0x7FFFFFFF) == 0x7F800000 if kind == "s" else (bits & 0x7FFFFFFFFFFFFFFF) == 0x7FF0000000000000

def sign_b(kind, bits):
    return (bits >> 31) & 1 if kind == "s" else (bits >> 63) & 1

def classify_equal(kind, got, exp_exact, exp_bits_special=None):
    """Compare Blood bits against an exact rational result (or special). Returns (ok, abs_err or None)."""
    if exp_bits_special is not None:
        tag = exp_bits_special
        if tag == "nan":
            return isnan_b(kind, got), None
        if tag == "+inf":
            return isinf_b(kind, got) and not sign_b(kind, got), None
        if tag == "-inf":
            return isinf_b(kind, got) and sign_b(kind, got), None
    want = rnd(kind, exp_exact)
    gv = fv(kind, got)
    if math.isnan(gv) or math.isinf(gv):
        return got == want, None
    return None, abs(Fraction(gv) - exp_exact)

def special_of_exact_sum(kind, terms_bits, extra_bits=()):
    """Determine NaN/Inf class of a sum if any input is nonfinite. terms_bits: list of products? simplified later."""

def randval(kind, rng, lo=-4, hi=4):
    x = rng.uniform(-1, 1) * 2.0 ** rng.randint(lo, hi)
    return fb(kind, x)

NAN = {"s": 0x7FC00000, "d": 0x7FF8000000000000}
INF = {"s": 0x7F800000, "d": 0x7FF0000000000000}
NINF = {"s": 0xFF800000, "d": 0xFFF0000000000000}
PZ = {"s": 0, "d": 0}
NZ = {"s": 0x80000000, "d": 0x8000000000000000}

def vec_storage(kind, vals, inc, pad_before=0, pad_after=1, fill=None):
    """Lay out logical vector vals with stride inc. Returns (storage bits list)."""
    if not vals:
        return [fill if fill is not None else fb(kind, 99.0)] * 0
    n = len(vals)
    size = pad_before + (n - 1) * inc + 1 + pad_after
    st = [fill if fill is not None else fb(kind, 77.0)] * size
    for i, v in enumerate(vals):
        st[pad_before + i * inc] = v
    return st

def mat_storage(kind, rows, cols, ld, get, pad_fill=None):
    """Row-major storage with leading dimension ld; get(i, j) -> bits."""
    if rows == 0 or cols == 0:
        return []
    size = (rows - 1) * ld + cols + (ld - cols)  # include padding to full last row
    size = max(size, (rows - 1) * ld + ld)
    st = [pad_fill if pad_fill is not None else fb(kind, 55.0)] * size
    for i in range(rows):
        for j in range(cols):
            st[i * ld + j] = get(i, j)
    return st

def enc_vec(kind, st):
    return f"{len(st):x}" + "".join(" " + fh(kind, b) for b in st)

STATS = {}

def note_ratio(cat, ratio):
    d = STATS.setdefault(cat, 0.0)
    if ratio > d:
        STATS[cat] = ratio
